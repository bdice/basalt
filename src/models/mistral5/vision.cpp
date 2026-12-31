// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (BF16 in, fp32 out), its weights streamed a layer at a time
// from page-locked RAM.
#include "models/mistral5/vision.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

namespace basalt::models::mistral5 {

namespace {

constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kCublasWorkspace = 32ull << 20;
constexpr float kResScale = 1.f / 16.f;   // FP16 residual stream scale (range +/- 1,048,064)
constexpr float kResEpsScale = kResScale * kResScale;
constexpr float kGuScale = 0.25f;         // FP16 gate|up scale before SwiGLU (range +/- 262,016)
constexpr float kActScale = 1.f / 16.f;   // FP16 SwiGLU output scale (range +/- 1,048,064)
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

bool vision_flash_on(int hd) {
    if (hd != 64 && hd != 128) return false;
    const char* e = std::getenv("MISTRAL5_VISION_FLASH");
    return !e || e[0] != '0';
}

bool vision_res_f32_env() {
    const char* e = std::getenv("MISTRAL5_VISION_RES_F32");
    return e && e[0] == '1';
}

// CPU fallback for non-resident streaming weights: exact power-of-two scale + BF16->FP16 in place.
bool stage_vision_weights_cpu(uint16_t* w, size_t count, float& scale) {
    uint16_t peak = 0;
    for (size_t i = 0; i < count; ++i) peak = std::max(peak, (uint16_t) (w[i] & 0x7fff));
    if (peak >= 0x7f80) return false;
    const int shift = std::min(24, 15 - ((int) (peak >> 7) - 127));
    const unsigned bias = (127 - 15 - shift) << 7;
    scale = std::ldexp(1.f, -shift);
    const float up = std::ldexp(1.f, shift);
    constexpr size_t block = 1024;
    for (size_t b = 0; b < count; b += block) {
        const size_t end = std::min(b + block, count);
        uint16_t low = 0x7fff;
        for (size_t i = b; i < end; ++i) low = std::min(low, (uint16_t) (w[i] & 0x7fff));
        if (low >= bias + 128) {
            for (size_t i = b; i < end; ++i)
                w[i] = (uint16_t) ((w[i] & 0x8000u) | (((w[i] & 0x7fffu) - bias) << 3));
        } else {
            for (size_t i = b; i < end; ++i) {
                const float x = std::bit_cast<float>((uint32_t) w[i] << 16);
                const __half_raw h = __float2half_rn(x * up);
                w[i] = h.x;
            }
        }
    }
    return true;
}

template<class Fn>
void parallel_rows(int total_rows, size_t work_elems, Fn&& fn) {
    const int threads = work_elems >= 262144 ? std::min<int>(8, std::max<int>(1, (int) std::thread::hardware_concurrency())) : 1;
    if (threads <= 1 || total_rows < threads * 4) {
        fn(0, total_rows);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t) threads - 1);
    const int chunk = (total_rows + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        const int y0 = t * chunk;
        const int y1 = std::min(total_rows, y0 + chunk);
        if (y0 < y1) workers.emplace_back([&, y0, y1] { fn(y0, y1); });
    }
    fn(0, std::min(total_rows, chunk));
    for (std::thread& w : workers) w.join();
}

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        parallel_rows(sh, (size_t) sh * W * 3, [&](int y0, int y1) {
            const size_t i0 = (size_t) y0 * W * 3, i1 = (size_t) y1 * W * 3;
            for (size_t i = i0; i < i1; ++i) rows[i] = (float) src.rgb[i];
        });
    } else {
        const Taps tx = taps(sw, W);
        parallel_rows(sh, (size_t) sh * W * 3, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const size_t b = (size_t) x * 4;
                        float v = 0.f;
                        for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                        rows[((size_t) y * W + x) * 3 + c] = v;
                    }
        });
    }
    const Taps ty = taps(sh, H);
    const float inv_s[3] = {1.f / (255.f * kStd[0]), 1.f / (255.f * kStd[1]), 1.f / (255.f * kStd[2])};
    const float bias[3] = {-kMean[0] / kStd[0], -kMean[1] / kStd[1], -kMean[2] / kStd[2]};
    const size_t plane = (size_t) H * W;
    parallel_rows(H, (size_t) H * W * 3, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            float* p0 = planar.data() + (size_t) y * W;
            float* p1 = p0 + plane;
            float* p2 = p1 + plane;
            if (H == sh && W == sw) {
                const float* r = rows.data() + (size_t) y * W * 3;
                for (int x = 0; x < W; ++x) {
                    p0[x] = r[3 * x + 0] * inv_s[0] + bias[0];
                    p1[x] = r[3 * x + 1] * inv_s[1] + bias[1];
                    p2[x] = r[3 * x + 2] * inv_s[2] + bias[2];
                }
            } else {
                const size_t b = (size_t) y * 4;
                const float* r0 = rows.data() + (size_t) ty.at[b + 0] * W * 3;
                const float* r1 = rows.data() + (size_t) ty.at[b + 1] * W * 3;
                const float* r2 = rows.data() + (size_t) ty.at[b + 2] * W * 3;
                const float* r3 = rows.data() + (size_t) ty.at[b + 3] * W * 3;
                const float w0 = ty.w[b + 0], w1 = ty.w[b + 1], w2 = ty.w[b + 2], w3 = ty.w[b + 3];
                for (int x = 0; x < W; ++x) {
                    const size_t o = (size_t) x * 3;
                    p0[x] = (r0[o + 0] * w0 + r1[o + 0] * w1 + r2[o + 0] * w2 + r3[o + 0] * w3) * inv_s[0] + bias[0];
                    p1[x] = (r0[o + 1] * w0 + r1[o + 1] * w1 + r2[o + 1] * w2 + r3[o + 1] * w3) * inv_s[1] + bias[1];
                    p2[x] = (r0[o + 2] * w0 + r1[o + 2] * w1 + r2[o + 2] * w2 + r3[o + 2] * w3) * inv_s[2] + bias[2];
                }
            }
        }
    });
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct Want {
    std::string name;
    int type;
    uint64_t bytes;
    uint64_t* at;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    LayerSlices ls;
    float adapter_scale = 1.f;
    std::vector<float> layer_scale;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    uint8_t* host = nullptr;   // page-locked: globals plus either all layers (pinned_all) or 2 streaming staging buffers
    uint8_t* dev_weights = nullptr;   // resident cudaMalloc copy (when >=20 GiB VRAM headroom; host freed after upload)
    uint64_t host_bytes = 0;
    bool pinned_all = false;
    int fd = -1;
    std::vector<std::array<uint64_t, 6>> layer_off;   // pack file offsets of each layer's 6 slices (when !pinned_all)
    // Opened at staging, before the expert tier fills the card: cublasCreate takes device memory outside the encode's
    // region, which a full card cannot give while a picture is read.
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    struct LtPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
        void destroy() {
            if (la) { cublasLtMatrixLayoutDestroy(la); la = nullptr; }
            if (lb) { cublasLtMatrixLayoutDestroy(lb); lb = nullptr; }
            if (lc) { cublasLtMatrixLayoutDestroy(lc); lc = nullptr; }
            if (desc) { cublasLtMatmulDescDestroy(desc); desc = nullptr; }
            valid = false;
        }
    };
    using LtKey = std::tuple<int, int, int, int, int>;   // (rows, in, outn, out_t, accumulate)
    std::map<LtKey, LtPlan> lt_cache;
    mutable std::mutex run_mu;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    uint8_t* work_buf = nullptr;
    uint64_t work_cap = 0;
    float* host_out = nullptr;
    size_t host_out_cap = 0;

    bool ensure_streams(std::string& err) {
        if (s) return true;
        bool ok = cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
                  cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
        for (int i = 0; ok && i < 2; ++i)
            ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
                 cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
        if (!ok) destroy_streams();
        return ok;
    }

    bool ensure_work(uint64_t need, std::string& err) {
        if (work_buf && work_cap >= need) return true;
        if (work_buf) {
            cudaFree(work_buf);
            work_buf = nullptr;
            work_cap = 0;
        }
        if (!cuda_ok(cudaMalloc((void**) &work_buf, need), "the encoder's buffers", err)) return false;
        work_cap = need;
        return true;
    }

    bool ensure_host_out(size_t floats, std::string& err) {
        if (host_out && host_out_cap >= floats) return true;
        if (host_out) {
            cudaFreeHost(host_out);
            host_out = nullptr;
            host_out_cap = 0;
        }
        if (!cuda_ok(cudaHostAlloc((void**) &host_out, floats * sizeof(float), cudaHostAllocDefault),
                     "the encoder's pinned output", err))
            return false;
        host_out_cap = floats;
        return true;
    }

    void destroy_streams() {
        if (work_buf) { cudaFree(work_buf); work_buf = nullptr; work_cap = 0; }
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) { cudaEventDestroy(ready[i]); ready[i] = nullptr; }
            if (freed[i]) { cudaEventDestroy(freed[i]); freed[i] = nullptr; }
        }
        if (s) { cudaStreamDestroy(s); s = nullptr; }
        if (cs) { cudaStreamDestroy(cs); cs = nullptr; }
    }

    ~Impl() {
        for (auto& kv : lt_cache) kv.second.destroy();
        lt_cache.clear();
        destroy_streams();
        if (host_out) cudaFreeHost(host_out);
        if (lt) cublasLtDestroy(lt);
        if (blas) cublasDestroy(blas);
        if (dev_weights) cudaFree(dev_weights);
        if (host) cudaFreeHost(host);
    }
    bool init(const Geometry& g, std::string& err) {
        W = g.v_width;
        F = g.v_ff;
        heads = g.v_heads;
        hd = g.v_width / g.v_heads;
        patch = g.v_patch;
        image = g.v_image;
        layers = g.v_layers;
        E = g.n_embd;
        theta = g.v_theta;
        text_eps = g.rms_eps;
        const int pp = 3 * patch * patch;
        if (patch * g.v_merge != kCell || hd % 4) {
            err = "an image encoder of another patch or head size";
            return false;
        }
        std::vector<Want> globals = {
            {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &g_patch},
            {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &g_ln_pre},
            {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &g_pre_proj},
            {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &g_merger},
            {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &g_ad_in},
            {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &g_ad_out},
        };
        // the patch embedding widened to fp32 (the pixels stay fp32), the rest as stored
        uint64_t o = 0;
        for (Want& w : globals) {
            *w.at = o;
            o += align(w.name == "v.patch_embd" ? w.bytes * 2 : w.bytes);
        }
        g_bytes = o;
        o = 0;
        auto slice = [&](uint64_t b) {
            const uint64_t at = o;
            o += align(b);
            return at;
        };
        ls.qkv = slice((uint64_t) 3 * W * W * 2);
        ls.out = slice((uint64_t) W * W * 2);
        ls.gate_up = slice((uint64_t) 2 * F * W * 2);
        ls.down = slice((uint64_t) W * F * 2);
        ls.attn_norm = slice((uint64_t) W * 4);
        ls.ffn_norm = slice((uint64_t) W * 4);
        ls.bytes = o;
        host_bytes = g_bytes + (uint64_t) layers * ls.bytes;
        return true;
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take((uint64_t) n * W * 2);
        r.big_bytes = (uint64_t) n * 3 * W * 2;
        // Fit the full MLP gate|up (BF16) + act (BF16) in one pass for typical screenshots (n <= 8192, e.g. 6820 patches)
        // when resident to eliminate weight re-reads per layer; larger or non-resident encodes fall back cleanly.
        if (dev_weights && n <= 8192)
            r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (uint64_t) F * 6);
        if (!vision_flash_on(hd))
            r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        if (!dev_weights) {
            r.globals = take(g_bytes);
            r.layer[0] = take(ls.bytes);
            r.layer[1] = take(ls.bytes);
        }
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes(const Geometry& g, int cols, int rows) {
    Impl m;
    std::string err;
    if (!m.init(g, err)) return 0;
    return m.carve(nullptr, cols > 0 && rows > 0 ? 4 * cols * rows : m.max_patches()).bytes;
}

uint64_t ImageEncoder::staged_bytes(const Geometry& g) { return staged_bytes_ring(g); }

bool ImageEncoder::stage(const Pack& pack, int fd, std::string& err, uint64_t ram_reserve,
                         const platform::HostMemory* hm_override) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    if (!m->init(g, err)) return false;
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    LayerSlices& ls = m->ls;
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &m->g_patch},
        {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &m->g_ln_pre},
        {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &m->g_pre_proj},
        {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &m->g_merger},
        {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &m->g_ad_in},
        {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &m->g_ad_out},
    };
    const uint64_t buffers = m->layers > 0 ? std::min<uint64_t>(2, (uint64_t) m->layers) * ls.bytes : 0;
    const uint64_t ring_bytes = m->g_bytes + buffers;
    const uint64_t full_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    m->fd = fd;
    if (ring_bytes != staged_bytes_ring(g) || full_bytes != staged_bytes_full(g)) {
        err = "the encoder's staged size differs from its plan";
        return false;
    }
    platform::HostMemory hm;
    const bool have_hm = hm_override ? (hm = *hm_override, true) : platform::host_available_memory(hm);
    const bool try_full = have_hm && can_pin_all(g, hm, ram_reserve);
    const char* res_env = std::getenv("MISTRAL5_VISION_RESIDENT");
    const bool want_resident = try_full && (!res_env || res_env[0] != '0');
    bool direct_resident = false;
    if (want_resident) {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
            free_vram >= full_bytes + (20ull << 30)) {
            if (cudaMalloc((void**) &m->dev_weights, full_bytes) == cudaSuccess) {
                direct_resident = true;
                m->pinned_all = true;
                m->host_bytes = full_bytes;
            }
        }
    }
    if (!direct_resident) {
        if (try_full && cudaHostAlloc((void**) &m->host, full_bytes, cudaHostAllocPortable) == cudaSuccess) {
            m->pinned_all = true;
            m->host_bytes = full_bytes;
        } else {
            if (try_full) (void) cudaGetLastError();   // clear failed full-pin attempt before ring fallback
            m->host = nullptr;
            m->pinned_all = false;
            m->host_bytes = ring_bytes;
            if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->host_bytes, cudaHostAllocPortable), "pinning the encoder's staging", err))
                return false;
        }
    }
    auto read = [&](const std::string& name, int type, uint64_t bytes, uint8_t* dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (!platform::pread_all(fd, dst, bytes, t->offset)) {
            err = "reading " + name + " failed";
            return false;
        }
        return true;
    };
    std::vector<uint8_t> stage_buf;
    if (direct_resident) stage_buf.resize(std::max<uint64_t>(m->g_bytes, ls.bytes));
    uint8_t* globals_dst = direct_resident ? stage_buf.data() : m->host;
    for (const Want& w : globals) {
        uint8_t* dst = globals_dst + *w.at;
        if (!read(w.name, w.type, w.bytes, dst)) return false;
        if (w.name == "v.patch_embd") {   // widen in place, from the end
            const uint64_t n = w.bytes / 2;
            const uint16_t* s = (const uint16_t*) dst;
            float* d = (float*) dst;
            for (uint64_t i = n; i-- > 0;) {
                const uint32_t u = (uint32_t) s[i] << 16;
                std::memcpy(d + i, &u, 4);
            }
        }
    }
    if (direct_resident) {
        if (!cuda_ok(cudaMemcpy(m->dev_weights, globals_dst, m->g_bytes, cudaMemcpyHostToDevice),
                     "uploading encoder globals", err))
            return false;
        if (!v_stage_bf16_to_f16((uint16_t*) (m->dev_weights + m->g_merger), (m->g_bytes - m->g_merger) / 2,
                                 m->adapter_scale, nullptr)) {
            err = "non-finite encoder weights";
            return false;
        }
    } else if (!stage_vision_weights_cpu((uint16_t*) (m->host + m->g_merger), (m->g_bytes - m->g_merger) / 2,
                                         m->adapter_scale)) {
        err = "non-finite encoder weights";
        return false;
    }
    if (m->pinned_all) {
        m->layer_scale.resize((size_t) m->layers, 1.f);
        for (int l = 0; l < m->layers; ++l) {
            uint8_t* base = direct_resident ? stage_buf.data() : (m->host + m->g_bytes + (uint64_t) l * ls.bytes);
            const std::string b = "v.blk." + std::to_string(l) + ".";
            if (!read(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, base + ls.qkv) ||
                !read(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, base + ls.out) ||
                !read(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, base + ls.gate_up) ||
                !read(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, base + ls.down) ||
                !read(b + "attn_norm", kTypeF32, (uint64_t) W * 4, base + ls.attn_norm) ||
                !read(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, base + ls.ffn_norm))
                return false;
            if (direct_resident) {
                uint8_t* dev_l = m->dev_weights + m->g_bytes + (uint64_t) l * ls.bytes;
                if (!cuda_ok(cudaMemcpy(dev_l, base, ls.bytes, cudaMemcpyHostToDevice), "uploading encoder layer", err))
                    return false;
                if (!v_stage_bf16_to_f16((uint16_t*) dev_l, ls.attn_norm / 2, m->layer_scale[(size_t) l], nullptr)) {
                    err = "non-finite encoder weights";
                    return false;
                }
            } else if (!stage_vision_weights_cpu((uint16_t*) base, ls.attn_norm / 2, m->layer_scale[(size_t) l])) {
                err = "non-finite encoder weights";
                return false;
            }
        }
    } else {
        m->layer_off.resize((size_t) m->layers);
        auto locate = [&](const std::string& name, int type, uint64_t bytes, uint64_t& off) {
            const TensorRef* t = pack.find(name);
            if (!t || t->type != type || t->bytes != bytes) {
                err = name + ": missing or not of the encoder's shape";
                return false;
            }
            off = t->offset;
            return true;
        };
        for (int l = 0; l < m->layers; ++l) {
            const std::string b = "v.blk." + std::to_string(l) + ".";
            std::array<uint64_t, 6>& off = m->layer_off[(size_t) l];
            if (!locate(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, off[0]) ||
                !locate(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, off[1]) ||
                !locate(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, off[2]) ||
                !locate(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, off[3]) ||
                !locate(b + "attn_norm", kTypeF32, (uint64_t) W * 4, off[4]) ||
                !locate(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, off[5]))
                return false;
        }
    }
    if (!blas_ok(cublasCreate(&m->blas), "cublasCreate", err)) return false;
    cublasSetMathMode(m->blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    if (cublasLtCreate(&m->lt) != CUBLAS_STATUS_SUCCESS) m->lt = nullptr;
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::prepare(const uint8_t* data, size_t bytes, Picture& pic, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, pic.img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {
        parallel_rows(pic.img.h, (size_t) pic.img.w * (size_t) pic.img.h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const size_t row_off = (size_t) y * (size_t) pic.img.w;
                for (int x = 0; x < pic.img.w; ++x) {
                    const size_t i = row_off + (size_t) x;
                    const int a = alpha[i];
                    for (int c = 0; c < 3; ++c) {
                        const int s = pic.img.rgb[i * 3 + c];
                        const int t = 255 * (255 - a) + s * a + 128;
                        pic.img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
                    }
                }
            }
        });
    }
    pic.plan = plan_image(pic.img.w, pic.img.h, impl_->image);
    return true;
}

bool ImageEncoder::encode(const Picture& pic, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                          int& w, int& h, std::string& err, const std::function<void()>& on_yield) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    const ImagePlan p = pic.plan;
    if (!run_impl(&pic.img, nullptr, p, rows, brk, end, err, on_yield)) return false;
    w = p.w();
    h = p.h();
    n_rows = p.block_rows();
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err,
                       const std::function<void()>& on_yield) {
    return run_impl(nullptr, &planar, p, out, nullptr, nullptr, err, on_yield);
}

bool ImageEncoder::run_impl(const vision::Image* rgb_src, const std::vector<float>* planar_src, const ImagePlan& p,
                            std::vector<float>& out, const float* brk, const float* end, std::string& err,
                            const std::function<void()>& on_yield) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.run_mu);
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() ||
        (planar_src && planar_src->size() != (size_t) 3 * p.w() * p.h()) ||
        (rgb_src && (rgb_src->w < 1 || rgb_src->h < 1 || rgb_src->rgb.size() != (size_t) rgb_src->w * rgb_src->h * 3))) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    const bool resident = m.dev_weights != nullptr;
    Impl::Region r = m.carve(nullptr, n);
    uint8_t* temp_base = nullptr;
    cublasHandle_t blas = m.blas;
    bool ok = m.ensure_streams(err);
    if (ok) {
        ok = resident ? m.ensure_work(r.bytes, err)
                      : cuda_ok(cudaMalloc((void**) &temp_base, r.bytes), "the encoder's buffers", err);
    }
    cudaStream_t s = m.s, cs = m.cs;
    if (ok) {
        r = m.carve(resident ? m.work_buf : temp_base, n);
        // the workspace after the stream: cublasSetStream resets a handle to the default pool, which this model's start
        // shrinks (ModelAdapter::blas_own_workspaces)
        cublasSetStream(blas, s);
        cublasSetWorkspace(blas, r.ws, kCublasWorkspace);
    }
    const uint8_t* globals_dev = resident ? m.dev_weights : r.globals;
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= scale * X[rows][in] . Wt[out][in]^T; X, Wt FP16, Y of type `out_t` (FP16 or FP32).
    // Uses cached cublasLt heuristic selection on sm_121+ so large ViT GEMMs avoid suboptimal Ampere fallback kernels.
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, float scale,
                      cudaDataType out_t, bool accumulate, void* probe_scratch = nullptr) {
        if (!ok) return false;
        const float beta = accumulate ? 1.f : 0.f;
        if (m.lt) {
            const Impl::LtKey key{rows_, in, outn, (int) out_t, accumulate ? 1 : 0};
            auto it = m.lt_cache.find(key);
            if (it == m.lt_cache.end()) {
                Impl::LtPlan plan;
                cublasLtMatmulPreference_t pref = nullptr;
                const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                const size_t ws_b = kCublasWorkspace;
                bool pok = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatrixLayoutCreate(&plan.la, CUDA_R_16F, in, outn, in) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatrixLayoutCreate(&plan.lb, CUDA_R_16F, in, rows_, in) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatrixLayoutCreate(&plan.lc, out_t, outn, rows_, outn) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                           cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b)) ==
                               CUBLAS_STATUS_SUCCESS;
                cublasLtMatmulHeuristicResult_t hr[16];
                int got = 0;
                if (pok && cublasLtMatmulAlgoGetHeuristic(m.lt, plan.desc, plan.la, plan.lb, plan.lc, plan.lc, pref, 16, hr, &got) ==
                               CUBLAS_STATUS_SUCCESS && got > 0) {
                    int best_i = -1;
                    for (int i = 0; i < got; ++i) {
                        if (hr[i].state == CUBLAS_STATUS_SUCCESS) { best_i = i; break; }
                    }
                    // Probe top heuristics once for large ViT GEMMs; never overwrite live Y when accumulate==true.
                    void* pC = accumulate ? probe_scratch : Y;
                    if (best_i >= 0 && got > 1 && pC && (int64_t) rows_ * in * outn >= 500000000ll) {
                        if (accumulate) (void) cudaMemsetAsync(pC, 0, (size_t) rows_ * outn * (out_t == CUDA_R_32F ? 4 : 2), s);
                        cudaEvent_t ea = nullptr, eb = nullptr;
                        if (cudaEventCreate(&ea) == cudaSuccess && cudaEventCreate(&eb) == cudaSuccess) {
                            float best_ms = 1e30f;
                            for (int i = 0; i < got; ++i) {
                                if (hr[i].state != CUBLAS_STATUS_SUCCESS) continue;
                                if (cublasLtMatmul(m.lt, plan.desc, &scale, Wt, plan.la, X, plan.lb, &beta, pC, plan.lc, pC, plan.lc,
                                                   &hr[i].algo, r.ws, kCublasWorkspace, s) != CUBLAS_STATUS_SUCCESS)
                                    continue;
                                if (cudaEventRecord(ea, s) != cudaSuccess) break;
                                bool run_ok = true;
                                for (int k = 0; k < 2 && run_ok; ++k)
                                    run_ok = cublasLtMatmul(m.lt, plan.desc, &scale, Wt, plan.la, X, plan.lb, &beta, pC, plan.lc, pC,
                                                            plan.lc, &hr[i].algo, r.ws, kCublasWorkspace, s) == CUBLAS_STATUS_SUCCESS;
                                if (!run_ok || cudaEventRecord(eb, s) != cudaSuccess || cudaEventSynchronize(eb) != cudaSuccess)
                                    continue;
                                float ms = 0.f;
                                if (cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess && ms < best_ms) {
                                    best_ms = ms;
                                    best_i = i;
                                }
                            }
                        }
                        if (ea) cudaEventDestroy(ea);
                        if (eb) cudaEventDestroy(eb);
                    }
                    if (best_i >= 0) {
                        plan.algo = hr[best_i].algo;
                        plan.valid = true;
                    }
                }
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
                if (!plan.valid) plan.destroy();
                it = m.lt_cache.emplace(key, plan).first;
            }
            if (it->second.valid) {
                const Impl::LtPlan& pl = it->second;
                ok = blas_ok(cublasLtMatmul(m.lt, pl.desc, &scale, Wt, pl.la, X, pl.lb, &beta, Y, pl.lc, Y, pl.lc,
                                            &pl.algo, r.ws, kCublasWorkspace, s),
                             "an encoder product", err);
                return ok;
            }
        }
        ok = blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &scale, Wt, CUDA_R_16F, in, X, CUDA_R_16F,
                                  in, &beta, Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                     "an encoder product", err);
        return ok;
    };
    float ring_scale[2]{};
    uint8_t* stage_base = resident ? nullptr : (m.host + m.g_bytes);
    auto fetch = [&](int l) {   // DMA layer l from pinned RAM when pinned_all, else stream through pinned stage[l % 2]
        if (resident || !ok) return;
        const int b = l & 1;
        if (m.pinned_all) {
            if (l >= 2 && !cuda_ok(cudaStreamWaitEvent(cs, m.freed[b], 0), "waiting for an encoder layer buffer", err)) {
                ok = false;
                return;
            }
            const uint8_t* src = stage_base + (uint64_t) l * m.ls.bytes;
            ok = cuda_ok(cudaMemcpyAsync(r.layer[b], src, m.ls.bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err) &&
                 cuda_ok(cudaEventRecord(m.ready[b], cs), "recording an encoder layer transfer", err);
            return;
        }
        if (l >= 2) {
            if (!cuda_ok(cudaEventSynchronize(m.freed[b]), "waiting for an encoder staging buffer", err) ||
                !cuda_ok(cudaStreamWaitEvent(cs, m.freed[b], 0), "waiting for an encoder layer buffer", err)) {
                ok = false;
                return;
            }
        }
        uint8_t* dst = stage_base + (uint64_t) b * m.ls.bytes;
        const std::array<uint64_t, 6>& off = m.layer_off[(size_t) l];
        const bool read_ok =
            platform::pread_all(m.fd, dst + m.ls.qkv, (uint64_t) 3 * W * W * 2, off[0]) &&
            platform::pread_all(m.fd, dst + m.ls.out, (uint64_t) W * W * 2, off[1]) &&
            platform::pread_all(m.fd, dst + m.ls.gate_up, (uint64_t) 2 * F * W * 2, off[2]) &&
            platform::pread_all(m.fd, dst + m.ls.down, (uint64_t) W * F * 2, off[3]) &&
            platform::pread_all(m.fd, dst + m.ls.attn_norm, (uint64_t) W * 4, off[4]) &&
            platform::pread_all(m.fd, dst + m.ls.ffn_norm, (uint64_t) W * 4, off[5]);
        if (!read_ok) {
            err = "reading encoder layer " + std::to_string(l) + " failed";
            ok = false;
            return;
        }
        if (!stage_vision_weights_cpu((uint16_t*) dst, m.ls.attn_norm / 2, ring_scale[b])) {
            err = "non-finite encoder weights";
            ok = false;
            return;
        }
        ok = cuda_ok(cudaMemcpyAsync(r.layer[b], dst, m.ls.bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err) &&
             cuda_ok(cudaEventRecord(m.ready[b], cs), "recording an encoder layer transfer", err);
    };
    const bool use_f16_res = !vision_res_f32_env();
    uint16_t* x_f16 = (uint16_t*) r.x;
    try {
        if (ok) {
            if (!resident) {
                ok = cuda_ok(cudaMemcpyAsync(r.globals, m.host, m.g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
                if (m.layers > 0) fetch(0);
                if (m.layers > 1) fetch(1);
            }
            // the patches: prefer GPU bicubic + CLIP normalize + patches directly from RGB uint8 when it fits in r.big
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            const uint64_t rowsf_b = align((uint64_t) n * pp * 4);
            const uint64_t rgb_b = rgb_src ? align((uint64_t) rgb_src->rgb.size()) : 0;
            const uint64_t horiz_b = rgb_src ? align((uint64_t) 3 * rgb_src->h * p.w() * 4) : 0;
            if (rgb_src && rowsf_b + rgb_b + horiz_b <= r.big_bytes) {
                uint8_t* rgb_dev = r.big + rowsf_b;
                float* horiz_dev = (float*) (rgb_dev + rgb_b);
                ok = ok && cuda_ok(cudaMemcpyAsync(rgb_dev, rgb_src->rgb.data(), rgb_src->rgb.size(), cudaMemcpyHostToDevice, s),
                                   "the picture", err);
                if (ok) v_preprocess_patches(rgb_dev, rgb_src->w, rgb_src->h, gx, gy, m.patch, horiz_dev, rowsf, s);
            } else {
                std::vector<float> planar_tmp;
                const std::vector<float>* pl_ptr = planar_src;
                if (!pl_ptr) {
                    if (on_yield) {
                        auto fut = std::async(std::launch::async, [&] { preprocess(*rgb_src, p, planar_tmp); });
                        while (fut.wait_for(std::chrono::milliseconds(5)) != std::future_status::ready) on_yield();
                        fut.get();
                    } else {
                        preprocess(*rgb_src, p, planar_tmp);
                    }
                    pl_ptr = &planar_tmp;
                }
                ok = ok && cuda_ok(cudaMemcpyAsync(pl, pl_ptr->data(), pl_ptr->size() * 4, cudaMemcpyHostToDevice, s),
                                   "the picture", err);
                if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            }
            ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, globals_dev + m.g_patch, CUDA_R_32F, pp,
                                            rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) {
                if (use_f16_res) v_rms_f16_scaled(pl, (const float*) (globals_dev + m.g_ln_pre), n, W, m.eps, kResScale, x_f16, s);
                else kernels::rms_norm_rows(pl, (const float*) (globals_dev + m.g_ln_pre), r.x, n, W, m.eps, s);
            }
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            if (resident && on_yield && l > 0 && (l % 5) == 0) {
                if (!cuda_ok(cudaStreamSynchronize(s), "vision yield sync", err)) {
                    ok = false;
                    break;
                }
                on_yield();
            }
            const int b = l & 1;
            if (!resident && !cuda_ok(cudaStreamWaitEvent(s, m.ready[b], 0), "waiting for an encoder layer transfer", err)) {
                ok = false;
                break;
            }
            const uint8_t* L = resident ? (m.dev_weights + m.g_bytes + (uint64_t) l * m.ls.bytes) : r.layer[b];
            const float lscale = m.pinned_all ? m.layer_scale[(size_t) l] : ring_scale[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            uint16_t* qkv = (uint16_t*) r.big;
            if (use_f16_res) v_rms_f16_from_f16(x_f16, (const float*) (L + m.ls.attn_norm), n, W, m.eps * kResEpsScale, r.h, s);
            else v_rms_f16_scaled(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, 1.f, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, lscale, CUDA_R_16F, false)) break;
            v_qkv_rope_f16(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
            const float scale = 1.f / std::sqrt((float) hd);
            if (vision_flash_on(hd)) {
                v_flash_attn_f16(r.q, r.k, r.v, n, H, hd, scale, r.h, s);
            } else {
                // fallback: head-major q/k/v [H][n][hd], materialize scores [H][qb][n] fp32
                for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                    const int qb = std::min(kQueryBlock, n - q0);
                    float* sc = (float*) r.big;
                    uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                    ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &scale, r.k, CUDA_R_16F, hd,
                                                            (long long) n * hd, r.q + (size_t) q0 * hd, CUDA_R_16F, hd,
                                                            (long long) n * hd, &zero, sc, CUDA_R_32F, n, (long long) qb * n, H,
                                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                 "the encoder's scores", err);
                    if (!ok) break;
                    v_softmax_f16(sc, (int64_t) H * qb, n, pr, s);
                    ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16F, hd,
                                                            (long long) n * hd, pr, CUDA_R_16F, n, (long long) qb * n, &zero,
                                                            r.h + (size_t) q0 * W, CUDA_R_16F, W, hd, H, CUBLAS_COMPUTE_32F,
                                                            CUBLAS_GEMM_DEFAULT),
                                 "the encoder's attention", err);
                }
            }
            if (use_f16_res) {
                if (!linear(r.h, L + m.ls.out, x_f16, n, W, W, lscale * kResScale, CUDA_R_16F, true, r.q)) break;
                v_rms_f16_from_f16(x_f16, (const float*) (L + m.ls.ffn_norm), n, W, m.eps * kResEpsScale, r.h, s);
            } else {
                if (!linear(r.h, L + m.ls.out, r.x, n, W, W, lscale, CUDA_R_32F, true, r.big)) break;
                v_rms_f16_scaled(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, 1.f, r.h, s);
            }
            // the MLP a chunk of rows at a time: gate|up FP16 (/4), then the gated product FP16 (/16) after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 6)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                uint16_t* gu = (uint16_t*) r.big;
                uint16_t* act = gu + (size_t) rc * 2 * F;
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, lscale * kGuScale, CUDA_R_16F, false)) break;
                v_swiglu_f16(gu, rc, F, 1.f / kGuScale, kActScale, act, s);
                if (use_f16_res) {
                    if (!linear(act, L + m.ls.down, x_f16 + (size_t) r0 * W, rc, F, W, lscale * (kResScale / kActScale),
                                CUDA_R_16F, true, r.q))
                        break;
                } else {
                    if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W, lscale / kActScale, CUDA_R_32F, true,
                                nullptr))
                        break;
                }
            }
            if (!resident) {
                if (ok && !cuda_ok(cudaEventRecord(m.freed[b], s), "recording encoder layer completion", err)) {
                    ok = false;
                    break;
                }
                if (ok && l + 2 < m.layers) fetch(l + 2);
            }
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            if (use_f16_res)
                v_rms_f16_from_f16(x_f16, (const float*) (globals_dev + m.g_pre_proj), n, W, m.text_eps * kResEpsScale, r.h, s);
            else
                v_rms_f16_scaled(r.x, (const float*) (globals_dev + m.g_pre_proj), n, W, m.text_eps, 1.f, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, globals_dev + m.g_merger, r.k, nm, 4 * W, W, m.adapter_scale, CUDA_R_16F, false);
            float* a = (float*) r.big;
            linear(r.k, globals_dev + m.g_ad_in, a, nm, W, E, m.adapter_scale, CUDA_R_32F, false);
            if (ok) v_gelu_f16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, globals_dev + m.g_ad_out, y, nm, E, E, m.adapter_scale, CUDA_R_32F, false);
            const size_t n_cells_f = (size_t) nm * E;
            ok = ok && m.ensure_host_out(n_cells_f, err) &&
                 cuda_ok(cudaMemcpyAsync(m.host_out, y, n_cells_f * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
            if (ok && !std::all_of(m.host_out, m.host_out + n_cells_f, [](float v) { return std::isfinite(v); })) {
                err = "non-finite encoder output";
                ok = false;
            }
            if (ok) {
                if (brk && end) {
                    out.resize((size_t) p.block_rows() * E);
                    float* o = out.data();
                    for (int row_i = 0; row_i < p.rows; ++row_i) {
                        std::memcpy(o, m.host_out + (size_t) row_i * p.cols * E, (size_t) p.cols * E * 4);
                        o += (size_t) p.cols * E;
                        std::memcpy(o, row_i + 1 == p.rows ? end : brk, (size_t) E * 4);
                        o += E;
                    }
                } else {
                    out.resize(n_cells_f);
                    std::memcpy(out.data(), m.host_out, n_cells_f * 4);
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (!resident && cs) cudaStreamSynchronize(cs);
    // back on the default stream and workspace
    cublasSetStream(blas, nullptr);
    if (temp_base) cudaFree(temp_base);
    return ok;
}

}  // namespace basalt::models::mistral5
