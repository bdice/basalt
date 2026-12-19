// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: read_norm, write_streams; the glue: relu2, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise), gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
//   5. the drafter's output head: mx8_to_q4_0 against the Q4_0 reference quantizer, byte for byte
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// The stream native_quantize_q8_1 requires (it refuses the default one).
void* q8_stream() {
    static cudaStream_t st = [] {
        cudaStream_t t = nullptr;
        cudaStreamCreate(&t);
        return t;
    }();
    return st;
}

// Whether the fused q8_1 blocks of `rows` x `n_in` values are the bytes native_quantize_q8_1 gives the plain kernel's output.
bool same_q8(const float* d_plain, const void* d_fused, int rows, int n_in) {
    const size_t bytes = basalt::kernels::native_q8_1_bytes(n_in, rows);
    void* d_ref = nullptr;
    cudaMalloc(&d_ref, bytes);
    basalt::kernels::native_quantize_q8_1(d_plain, d_ref, n_in, rows, q8_stream());
    cudaStreamSynchronize((cudaStream_t) q8_stream());
    std::vector<uint8_t> a(bytes), b(bytes);
    cudaMemcpy(a.data(), d_ref, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_fused, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_ref);
    return a == b;
}

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = rnd((size_t) R * kStreams * W, -2, 2, 1), lg = rnd(kStreams, -2, 2, 2), w = rnd(W, 0.5f, 1.5f, 3);
    auto up = rnd((size_t) R * W, -1, 1, 4), wl = rnd(kStreams, -1, 1, 5), rl = rnd(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    float* d_out = zeros<float>((size_t) R * W);
    read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr);
    std::vector<double> ref((size_t) R * W);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            double v = 0;
            for (int s = 0; s < kStreams; ++s) v += sig(lg[s]) * st[((size_t) r * kStreams + s) * W + i];
            ref[(size_t) r * W + i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * w[i];
    }
    expect(rel_err(host(d_out, ref.size()), ref, 1e-2) < 1e-4, "read_norm");
    write_streams(d_st, d_up, d_wl, d_rl, mf, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * up[(size_t) r * W + i];
            }
    expect(rel_err(host(d_st, rs.size()), rs, 1e-2) < 1e-5, "write_streams");

    // Two reads of the same streams in one launch are each the read_norm of its own, bit for bit.
    {
        auto lg2 = rnd(kStreams, -2, 2, 21), w2 = rnd(W, 0.5f, 1.5f, 22);
        float *d_lg2 = dev(lg2), *d_w2 = dev(w2);
        float *ra = zeros<float>((size_t) R * W), *rb = zeros<float>((size_t) R * W);
        float *oa = zeros<float>((size_t) R * W), *ob = zeros<float>((size_t) R * W);
        read_norm(d_st, d_lg, d_w, eps, R, W, ra, nullptr);
        read_norm(d_st, d_lg2, d_w2, eps, R, W, rb, nullptr);
        read_norm2(d_st, d_lg, d_w, oa, d_lg2, d_w2, ob, eps, R, W, nullptr);
        expect(host(oa, (size_t) R * W) == host(ra, (size_t) R * W), "read_norm2 first read is bitwise read_norm");
        expect(host(ob, (size_t) R * W) == host(rb, (size_t) R * W), "read_norm2 second read is bitwise read_norm");
    }
    // a row that is not a multiple of the block's width has every column updated once
    {
        const int Wn = 1000;
        auto sn = rnd((size_t) 3 * kStreams * Wn, -2, 2, 23), un = rnd((size_t) 3 * Wn, -1, 1, 24);
        float *d_sn = dev(sn), *d_un = dev(un);
        write_streams(d_sn, d_un, d_wl, d_rl, mf, 3, Wn, nullptr);
        std::vector<double> rn(sn.size());
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < kStreams; ++s)
                for (int i = 0; i < Wn; ++i) {
                    const size_t at = ((size_t) r * kStreams + s) * Wn + i;
                    rn[at] = sn[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * un[(size_t) r * Wn + i];
                }
        expect(rel_err(host(d_sn, rn.size()), rn, 1e-2) < 1e-5, "write_streams a row not a multiple of the block");
    }

    // write_streams with an addend is the add followed by the write_streams, bit for bit
    {
        auto ad = rnd((size_t) R * W, -1, 1, 25);
        auto st2 = rnd((size_t) R * kStreams * W, -2, 2, 26);
        float *d_ad = dev(ad), *d_s1 = dev(st2), *d_s2 = dev(st2), *d_sum = zeros<float>((size_t) R * W);
        add(d_ad, d_up, d_sum, (int64_t) R * W, nullptr);
        write_streams(d_s1, d_sum, d_wl, d_rl, mf, R, W, nullptr);
        write_streams(d_s2, d_up, d_wl, d_rl, mf, R, W, nullptr, d_ad);
        expect(host(d_s2, st2.size()) == host(d_s1, st2.size()), "write_streams with an addend is bitwise the add then the write");
    }

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");

    // relu2_q8_1: blocks whose scale runs over many octaves, and blocks that are all zero (every input negative)
    {
        const int K = 4096, RW = 16;
        auto xw = rnd((size_t) RW * K, -1, 1, 8);
        std::mt19937 g(9);
        for (size_t b = 0; b < xw.size() / 32; ++b) {
            const float scale = std::ldexp(1.0f, (int) (g() % 15) - 12);
            const bool neg = g() % 8 == 0;
            for (int i = 0; i < 32; ++i) xw[b * 32 + i] = (neg ? -std::fabs(xw[b * 32 + i]) : xw[b * 32 + i]) * scale * 40.f;
        }
        float *d_xw = dev(xw), *d_yw = zeros<float>(xw.size());
        void* d_q = nullptr;
        cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(K, RW));
        relu2(d_xw, d_yw, (int64_t) xw.size(), 16.f, nullptr);
        for (const int rows : {1, 3, 16}) {
            cudaMemset(d_q, 0, basalt::kernels::native_q8_1_bytes(K, RW));
            relu2_q8_1(d_xw, d_q, rows, K, 16.f, nullptr);
            expect(same_q8(d_yw, d_q, rows, K), "relu2_q8_1 is relu2 then native_quantize_q8_1");
        }
        std::printf("bench relu2 + native_quantize_q8_1, 8 rows x 4096: %.1f us\n", time_us([&] {
                        relu2(d_xw, d_yw, 8 * K, 16.f, q8_stream());
                        basalt::kernels::native_quantize_q8_1(d_yw, d_q, K, 8, q8_stream());
                    }));
        std::printf("bench relu2_q8_1, 8 rows x 4096: %.1f us\n", time_us([&] { relu2_q8_1(d_xw, d_q, 8, K, 16.f, q8_stream()); }));
        cudaFree(d_xw);
        cudaFree(d_yw);
        cudaFree(d_q);
    }

    // relu2_quantize: the planes relu2 then quantize_tokens write, bit for bit, and the values they stand for
    {
        namespace mx = basalt::prefill::mxfp8;
        const int64_t rows = 37, cols = 384, n = rows * cols;
        auto in = rnd((size_t) n, -30, 30, 71);
        std::fill(in.begin(), in.begin() + cols, -5.f);   // a row of blocks that all quantize to zero
        float *d_in = dev(in), *d_t = zeros<float>((size_t) n);
        const size_t bytes = mx::act_bytes(rows, cols);
        void *a_old = nullptr, *a_new = nullptr;
        cudaMalloc(&a_old, bytes);
        cudaMalloc(&a_new, bytes);
        relu2(d_in, d_t, n, 16.f, nullptr);
        mx::quantize_tokens(d_t, rows, cols, cols, a_old, nullptr);
        mx::relu2_quantize(d_in, rows, cols, cols, 16.f, a_new, nullptr);
        const auto bo = host(static_cast<const uint8_t*>(a_old), bytes), bn = host(static_cast<const uint8_t*>(a_new), bytes);
        expect(bo == bn, "relu2_quantize is bitwise relu2 then quantize_tokens");
        const size_t soff = ((size_t) n + 15) & ~(size_t) 15;
        double worst = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const double v = std::max(16.0 * std::tanh(in[(size_t) (r * cols + c)] / 16.0), 0.0), ref = v * v;
                const double scale = std::ldexp(1.0, (int) bn[soff + (size_t) (r * (cols / 32) + c / 32)] - 127);
                const double got = e4m3(bn[(size_t) (r * cols + c)]) * scale;
                worst = std::max(worst, std::fabs(got - ref) - (0.07 * std::fabs(ref) + scale * std::ldexp(1.0, -9)));
            }
        expect(worst <= 0, "relu2_quantize values within E4M3 rounding of the host");

        const int64_t brows = 16384, bcols = 4096, bn_el = brows * bcols;
        float *b_in = dev(rnd((size_t) bn_el, -30, 30, 72)), *b_t = zeros<float>((size_t) bn_el);
        void* b_a = nullptr;
        cudaMalloc(&b_a, mx::act_bytes(brows, bcols));
        const double moved = (double) bn_el * (4.0 + 1.0 + 1.0 / 32);
        const double us_new = time_us([&] { mx::relu2_quantize(b_in, brows, bcols, bcols, 16.f, b_a, nullptr); }, 10);
        const double us_old = time_us([&] {
            relu2(b_in, b_t, bn_el, 16.f, nullptr);
            mx::quantize_tokens(b_t, brows, bcols, bcols, b_a, nullptr);
        }, 10);
        // the whole bench input, bit for bit (no padding between the planes: rows * cols is a multiple of 16)
        void* b_b = nullptr;
        cudaMalloc(&b_b, mx::act_bytes(brows, bcols));
        mx::relu2_quantize(b_in, brows, bcols, bcols, 16.f, b_a, nullptr);
        relu2(b_in, b_t, bn_el, 16.f, nullptr);
        mx::quantize_tokens(b_t, brows, bcols, bcols, b_b, nullptr);
        const size_t nb = mx::act_bytes(brows, bcols);
        expect(host(static_cast<const uint8_t*>(b_a), nb) == host(static_cast<const uint8_t*>(b_b), nb),
               "relu2_quantize is bitwise relu2 then quantize_tokens over 16384 x 4096");
        std::printf("bench relu2_quantize 16384 rows x 4096: %.0f us (%.0f GB/s); relu2 then quantize_tokens %.0f us\n", us_new,
                    moved / us_new / 1e3, us_old);
        for (void* p : {(void*) d_in, (void*) d_t, a_old, a_new, (void*) b_in, (void*) b_t, b_a, b_b}) cudaFree(p);
    }

    // latent_combine over k = 10 slots of 768
    const int K = 10, L = 768;
    auto e = rnd((size_t) R * K * L, -1, 1, 8), wr = rnd((size_t) R * K, 0, 1, 9), nm = rnd(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    expect(rel_err(host(d_lc, lc.size()), lc, 1e-2) < 1e-4, "latent_combine");

    // the ends of the kernel's shape: a width that is not a multiple of the block, the most columns and slots, a single
    // slot of a few columns
    for (const auto& [K2, L2] : {std::pair<int, int>{3, 1000}, {16, 1024}, {1, 5}}) {
        auto e2 = rnd((size_t) R * K2 * L2, -1, 1, 11), w2 = rnd((size_t) R * K2, 0, 1, 12), n2 = rnd(L2, 0.5f, 1.5f, 13);
        float *d_e2 = dev(e2), *d_w2 = dev(w2), *d_n2 = dev(n2), *d_o2 = zeros<float>((size_t) R * L2);
        latent_combine(d_e2, d_w2, R, K2, L2, d_n2, eps, d_o2, nullptr);
        std::vector<double> ref((size_t) R * L2);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < L2; ++i) {
                double v = 0;
                for (int j = 0; j < K2; ++j) v += (double) w2[(size_t) r * K2 + j] * e2[((size_t) r * K2 + j) * L2 + i];
                ref[(size_t) r * L2 + i] = v;
                ss += v * v;
            }
            for (int i = 0; i < L2; ++i) ref[(size_t) r * L2 + i] *= n2[i] / std::sqrt(ss / L2 + eps);
        }
        expect(rel_err(host(d_o2, ref.size()), ref, 1e-2) < 1e-4, "latent_combine at the ends of its shape");
    }

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_lc, (void*) d_he,
                    (void*) d_hh, (void*) d_cat})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
void test_gdp() {
    GdpShape s;
    s.heads = 4;   // the release's 24 heads are 24 of these; fewer keep the host reference short
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, nullptr);
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // gdp_prep: one call over the rows is bitwise the rows one at a time, on the shape above and the release's 24 heads
    for (const int Hp : {H, 24}) {
        GdpShape gs;
        gs.heads = Hp;
        const int Cp = gs.conv_cols(), ABp = Hp * (1 + gs.n);
        auto cv = rnd((size_t) R * Cp, -3, 3, 28), abv = rnd((size_t) R * ABp, -2, 2, 29);
        auto alp = rnd(Hp, -1, 1, 30), dtp = rnd(Hp, -1, 1, 31);
        float *c_all = dev(cv), *c_one = dev(cv), *a_all = dev(abv), *a_one = dev(abv), *d_alp = dev(alp), *d_dtp = dev(dtp);
        gdp_prep(c_all, a_all, ABp, d_alp, d_dtp, R, gs, nullptr);
        for (int r = 0; r < R; ++r)
            gdp_prep(c_one + (size_t) r * Cp, a_one + (size_t) r * ABp, ABp, d_alp, d_dtp, 1, gs, nullptr);
        expect(host(c_all, cv.size()) == host(c_one, cv.size()) && host(a_all, abv.size()) == host(a_one, abv.size()),
               "gdp_prep rows one at a time are bitwise the call");
        for (void* p : {(void*) c_all, (void*) c_one, (void*) a_all, (void*) a_one, (void*) d_alp, (void*) d_dtp}) cudaFree(p);
    }

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, nullptr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // gdp_gate_norm_q8_1 against gdp_gate_norm then native_quantize_q8_1, over window and chunk row counts
    {
        const int K = H * kGdpV;
        void* d_q = nullptr;
        cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(K, R));
        for (const int rows : {1, 3, 16, R}) {
            gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, rows, s, d_y, nullptr);
            cudaMemset(d_q, 0, basalt::kernels::native_q8_1_bytes(K, R));
            gdp_gate_norm_q8_1(d_out, d_g, ld, d_gw, 1e-5f, rows, s, d_q, nullptr);
            expect(same_q8(d_y, d_q, rows, K), "gdp_gate_norm_q8_1 is gdp_gate_norm then native_quantize_q8_1");
        }
        cudaFree(d_q);
        GdpShape full;
        const int RW = 8, KF = full.heads * kGdpV;
        float *f_x = dev(rnd((size_t) RW * KF, -1, 1, 34)), *f_g = dev(rnd((size_t) RW * KF, -2, 2, 35));
        float *f_w = dev(rnd(KF, 0.5f, 1.5f, 36)), *f_y = zeros<float>((size_t) RW * KF);
        void* f_q = nullptr;
        cudaMalloc(&f_q, basalt::kernels::native_q8_1_bytes(KF, RW));
        std::printf("bench gdp_gate_norm + native_quantize_q8_1, 8 rows x 24 heads: %.1f us\n", time_us([&] {
                        gdp_gate_norm(f_x, f_g, KF, f_w, 1e-5f, RW, full, f_y, q8_stream());
                        basalt::kernels::native_quantize_q8_1(f_y, f_q, KF, RW, q8_stream());
                    }));
        std::printf("bench gdp_gate_norm_q8_1, 8 rows x 24 heads: %.1f us\n",
                    time_us([&] { gdp_gate_norm_q8_1(f_x, f_g, KF, f_w, 1e-5f, RW, full, f_q, q8_stream()); }));
        for (void* p : {(void*) f_x, (void*) f_g, (void*) f_w, (void*) f_y, f_q}) cudaFree(p);
    }

    // Multi-row GdpSlots record/commit + separate state_out parity against single-slot decode_window + partial settle
    {
        constexpr int NS = 3;
        const Seg hsegs[NS] = {{0, 1}, {1, 4}, {5, 3}};
        const int TR = 8;
        const size_t cs_n = (size_t) (s.conv - 1) * C, st_n = (size_t) H * kGdpV * kGdpK;
        auto mproj = rnd((size_t) TR * ld, -1, 1, 91), mab = rnd((size_t) TR * ABW, -2, 2, 92);
        float *d_mp = dev(mproj), *d_ma = dev(mab), *d_mc = zeros<float>((size_t) TR * C),
              *d_mo = zeros<float>((size_t) TR * H * kGdpV);
        std::vector<float*> cs_b(NS), st_b(NS), sto_b(NS), ri_b(NS, nullptr), ra_b(NS, nullptr);
        std::vector<std::vector<float>> cs_init(NS), st_init(NS);
        for (int i = 0; i < NS; ++i) {
            cs_init[i] = rnd(cs_n, -1, 1, 100 + i);
            st_init[i] = rnd(st_n, -0.2f, 0.2f, 110 + i);
            cs_b[i] = dev(cs_init[i]);
            st_b[i] = dev(st_init[i]);
            sto_b[i] = hsegs[i].rows > 1 ? zeros<float>(st_n) : st_b[i];
            if (hsegs[i].rows > 1) {
                ri_b[i] = zeros<float>((size_t) hsegs[i].rows * C);
                ra_b[i] = zeros<float>((size_t) hsegs[i].rows * ABW);
            }
        }
        Seg* d_segs = dev(std::vector<Seg>(hsegs, hsegs + NS));
        float **d_cs = dev(cs_b), **d_st = dev(st_b), **d_sto = dev(sto_b), **d_ri = dev(ri_b), **d_ra = dev(ra_b);
        GdpSlots gs;
        gs.segs = d_segs, gs.conv_state = d_cs, gs.state = d_st, gs.state_out = d_sto, gs.rec_in = d_ri, gs.rec_ab = d_ra;
        gs.nseg = NS, gs.max_rows = 4;
        gdp_conv(d_mp, ld, d_w, gs, TR, s, d_mc, nullptr);
        gdp_conv_commit(d_mp, ld, gs, TR, s, nullptr);
        gdp_prep(d_mc, d_ma, ABW, d_al, d_dt, TR, s, nullptr);
        gdp_record_ab(d_ma, ABW, gs, s, nullptr);
        gdp_scan(d_mc, d_ma, ABW, gs, TR, s, d_mo, nullptr);
        const auto bout = host(d_mo, (size_t) TR * H * kGdpV);
        for (int i = 0; i < NS; ++i) {
            const int r0 = hsegs[i].row0, nr = hsegs[i].rows;
            float *sc = dev(cs_init[i]), *ss = dev(st_init[i]), *sso = zeros<float>(st_n);
            float *rc = zeros<float>((size_t) nr * C), *ra = dev(std::vector<float>(mab.begin() + (size_t) r0 * ABW,
                                                                                   mab.begin() + (size_t) (r0 + nr) * ABW));
            float* ro = zeros<float>((size_t) nr * H * kGdpV);
            gdp_conv(d_mp + (size_t) r0 * ld, ld, d_w, sc, nr, s, rc, nullptr);
            gdp_prep(rc, ra, ABW, d_al, d_dt, nr, s, nullptr);
            gdp_scan(rc, ra, ABW, ss, sso, nr, s, ro, nullptr);
            const auto ref_o = host(ro, (size_t) nr * H * kGdpV);
            expect(std::equal(ref_o.begin(), ref_o.end(), bout.begin() + (size_t) r0 * H * kGdpV),
                   "GdpSlots multi-row scan output is bitwise single-slot");
            expect(host(sto_b[i], st_n) == host(sso, st_n), "GdpSlots state_out is bitwise single-slot");
            if (nr == 1) {
                gdp_conv_commit(d_mp + (size_t) r0 * ld, ld, 0, sc, 1, 1, s, nullptr);
                expect(host(cs_b[i], cs_n) == host(sc, cs_n), "GdpSlots T=1 conv_state commits in place");
            } else {
                expect(host(cs_b[i], cs_n) == cs_init[i], "GdpSlots T>1 leaves conv_state untouched");
                expect(host(st_b[i], st_n) == st_init[i], "GdpSlots T>1 leaves state untouched");
                expect(host(ra_b[i], (size_t) nr * ABW) == host(ra, (size_t) nr * ABW), "GdpSlots rec_ab is bitwise");
                // Simulate partial settle(kept = 2) using recorded rec_in and rec_ab
                const int kept = 2;
                float *sc_r = zeros<float>((size_t) nr * C), *sa_z = zeros<float>((size_t) nr * ABW);
                gdp_conv(ri_b[i], C, d_w, cs_b[i], nr, s, sc_r, nullptr);
                gdp_prep(sc_r, sa_z, ABW, d_al, d_dt, nr, s, nullptr);
                gdp_scan(sc_r, ra_b[i], ABW, st_b[i], st_b[i], kept, s, nullptr, nullptr);
                gdp_conv_commit(ri_b[i], C, 0, cs_b[i], 1, kept, s, nullptr);
                gdp_scan(rc, ra, ABW, ss, ss, kept, s, nullptr, nullptr);
                gdp_conv_commit(d_mp + (size_t) r0 * ld, ld, 0, sc, 1, kept, s, nullptr);
                expect(host(st_b[i], st_n) == host(ss, st_n) && host(cs_b[i], cs_n) == host(sc, cs_n),
                       "GdpSlots partial settle from records is bitwise single-slot");
                cudaFree(sc_r), cudaFree(sa_z);
            }
            for (void* p : {(void*) sc, (void*) ss, (void*) sso, (void*) rc, (void*) ra, (void*) ro}) cudaFree(p);
        }
        for (int i = 0; i < NS; ++i) {
            cudaFree(cs_b[i]), cudaFree(st_b[i]);
            if (hsegs[i].rows > 1) cudaFree(sto_b[i]), cudaFree(ri_b[i]), cudaFree(ra_b[i]);
        }
        for (void* p : {(void*) d_mp, (void*) d_ma, (void*) d_mc, (void*) d_mo, (void*) d_segs, (void*) d_cs, (void*) d_st,
                        (void*) d_sto, (void*) d_ri, (void*) d_ra})
            cudaFree(p);
    }

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, topk, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        {   // a decode window at a long context: its rows are the last positions of 131,072 keys
            const int64_t LK = 131072;
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                float* l_sc = dev(rnd((size_t) LR * LK, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x 131072 keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, LK, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, LK, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// The top-k of long rows over several blocks: the keys the reference takes, in position order, and the same keys as one block
// a row (`wide` rows fill any card, so those take the whole-row kernel).
void test_topk_split() {
    const int top_k = 2048, wide = 512;
    const int64_t LK = 200000;
    // Prompt scratch is sized for a full pass but reused for the last, possibly much shorter, pass.
    const size_t capacity = idx_topk_scratch_bytes(wide, top_k, LK);
    bool fits = capacity > 0;
    for (int rows = 1; rows < wide; ++rows) fits = fits && idx_topk_scratch_bytes(rows, top_k, LK) <= capacity;
    expect(fits, "idx_topk scratch covers every partial pass");
    if (!fits) return;
    struct Case {
        const char* name;
        int64_t n;
        int kind;
    };
    for (const Case cs : {Case{"random", 200000, 0}, Case{"ties", 150001, 1}, Case{"ties above the rest", 66000, 2},
                          Case{"two chunks", 40000, 0}, Case{"one chunk", 20000, 0}}) {
        auto v = rnd((size_t) LK, -1, 1, 70 + cs.kind);
        if (cs.kind == 1)
            for (auto& x : v) x = std::floor(x * 8.f) / 8.f;
        if (cs.kind == 2)
            for (size_t i = 0; i < v.size(); i += 13) v[i] = 2.f;
        float* d_s = dev(v);
        const std::vector<int32_t> p1(1, (int32_t) (cs.n - 1)), pw(wide, (int32_t) (cs.n - 1));
        int32_t *d_p1 = dev(p1), *d_pw = dev(pw);
        int32_t *d_a = zeros<int32_t>(top_k), *d_b = zeros<int32_t>((size_t) wide * top_k);
        void* scr = zeros<uint8_t>(capacity);
        idx_topk(d_s, 0, d_p1, 1, top_k, LK, d_a, scr, nullptr);
        idx_topk(d_s, 0, d_pw, wide, top_k, LK, d_b, nullptr, nullptr);
        cudaDeviceSynchronize();
        const auto a = host(d_a, (size_t) top_k), b = host(d_b, (size_t) wide * top_k);
        std::vector<int> k((size_t) cs.n);
        std::iota(k.begin(), k.end(), 0);
        std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        k.resize(top_k);
        std::sort(k.begin(), k.end());
        bool one = true;
        for (int r = 0; r < wide; ++r) one = one && std::equal(a.begin(), a.end(), b.begin() + (size_t) r * top_k);
        expect(std::equal(k.begin(), k.end(), a.begin()), (std::string("idx_topk over blocks matches the reference: ") + cs.name).c_str());
        expect(one, (std::string("idx_topk over blocks is the whole-row kernel's: ") + cs.name).c_str());
        for (void* p : {(void*) d_s, (void*) d_p1, (void*) d_pw, (void*) d_a, (void*) d_b, scr}) cudaFree(p);
    }
}

// Several slots in one call: the rows of each segment write and read their own cache, and every result is bitwise what the
// one-cache calls give that segment alone.
void test_segments() {
    const int heads = 16, D = kSdsaHeadDim, ih = 4, top_k = 64, ns = 3, R = 6;
    const int lens[ns] = {3000, 5000, 9000};   // keys a slot holds; the call's rows are its last ones
    const int nr[ns] = {1, 3, 2};
    const int64_t kld = 2 * D + 32, MK = 9000, kwld = kIdxDim + ih;
    const size_t kvb = kv_row_bytes(KvFmt::Fp8);
    SdsaCache one[ns], tab[ns];
    std::vector<Seg> segs(ns);
    std::vector<int32_t> cpos;
    std::vector<float> ckv, ckw, ciq, cqf, cqw;   // the call's rows: inputs, and the one-cache calls' indexer outputs
    int row0 = 0;
    for (int sg = 0; sg < ns; ++sg) {
        const int N = lens[sg];
        auto kv = rnd((size_t) N * kld, -3, 3, 100 + sg), kw = rnd((size_t) N * kwld, -2, 2, 110 + sg);
        auto iq = rnd((size_t) N * ih * kIdxDim, -2, 2, 120 + sg), kn = rnd(kIdxDim, 0.5f, 1.5f, 130), kb = rnd(kIdxDim, -0.1f, 0.1f, 131);
        std::vector<int32_t> pos(N);
        std::iota(pos.begin(), pos.end(), 0);
        float *d_kv = dev(kv), *d_kw = dev(kw), *d_iq = dev(iq), *d_kn = dev(kn), *d_kb = dev(kb);
        int32_t* d_pos = dev(pos);
        float *d_qf = zeros<float>((size_t) N * ih * kIdxDim), *d_qw = zeros<float>((size_t) N * ih);
        one[sg].kv = zeros<uint8_t>((size_t) N * kvb);
        one[sg].idx = zeros<uint8_t>((size_t) N * kIdxRowBytes);
        kv_store(d_kv, d_kv + D, kld, d_pos, N, one[sg], nullptr);
        idx_prepare(d_iq, d_kw, kwld, d_kn, d_kb, 1e-6f, d_pos, N, ih, 0.125f, one[sg], d_qf, d_qw, nullptr);
        cudaDeviceSynchronize();
        const auto qf = host(d_qf, (size_t) N * ih * kIdxDim), qw = host(d_qw, (size_t) N * ih);
        for (int j = N - nr[sg]; j < N; ++j) {
            cpos.push_back(j);
            ckv.insert(ckv.end(), kv.begin() + (size_t) j * kld, kv.begin() + (size_t) (j + 1) * kld);
            ckw.insert(ckw.end(), kw.begin() + (size_t) j * kwld, kw.begin() + (size_t) (j + 1) * kwld);
            ciq.insert(ciq.end(), iq.begin() + (size_t) j * ih * kIdxDim, iq.begin() + (size_t) (j + 1) * ih * kIdxDim);
            cqf.insert(cqf.end(), qf.begin() + (size_t) j * ih * kIdxDim, qf.begin() + (size_t) (j + 1) * ih * kIdxDim);
            cqw.insert(cqw.end(), qw.begin() + (size_t) j * ih, qw.begin() + (size_t) (j + 1) * ih);
        }
        segs[sg] = {row0, nr[sg]};
        row0 += nr[sg];
        // the segment's own cache for the table call: the slot's keys but for the call's rows
        tab[sg].kv = zeros<uint8_t>((size_t) N * kvb);
        tab[sg].idx = zeros<uint8_t>((size_t) N * kIdxRowBytes);
        cudaMemcpy(tab[sg].kv, one[sg].kv, (size_t) (N - nr[sg]) * kvb, cudaMemcpyDeviceToDevice);
        cudaMemcpy(tab[sg].idx, one[sg].idx, (size_t) (N - nr[sg]) * kIdxRowBytes, cudaMemcpyDeviceToDevice);
        for (void* q : {(void*) d_kv, (void*) d_kw, (void*) d_iq, (void*) d_kn, (void*) d_kb, (void*) d_pos, (void*) d_qf, (void*) d_qw})
            cudaFree(q);
    }
    auto same = [](const void* a, const void* b, size_t n) {
        std::vector<uint8_t> x(n), y(n);
        cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost);
        cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost);
        return x == y;
    };
    std::vector<SdsaCache> tabs(tab, tab + ns);
    SdsaRows rows;
    rows.segs = dev(segs);
    rows.caches = dev(tabs);
    rows.nseg = ns;
    rows.max_rows = 3;
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 130), kb = rnd(kIdxDim, -0.1f, 0.1f, 131);
    float *d_kn = dev(kn), *d_kb = dev(kb), *d_ckv = dev(ckv), *d_ckw = dev(ckw), *d_ciq = dev(ciq);
    int32_t* d_cpos = dev(cpos);
    float *d_qf = zeros<float>((size_t) R * ih * kIdxDim), *d_qw = zeros<float>((size_t) R * ih);
    kv_store(d_ckv, d_ckv + D, kld, d_cpos, R, rows, nullptr);
    idx_prepare(d_ciq, d_ckw, kwld, d_kn, d_kb, 1e-6f, d_cpos, R, ih, 0.125f, rows, d_qf, d_qw, nullptr);
    cudaDeviceSynchronize();
    bool caches = true;
    for (int sg = 0; sg < ns; ++sg)
        caches = caches && same(tab[sg].kv, one[sg].kv, (size_t) lens[sg] * kvb) && same(tab[sg].idx, one[sg].idx, (size_t) lens[sg] * kIdxRowBytes);
    expect(caches, "segments: kv_store and idx_prepare write each slot's cache as the one-cache calls");
    expect(host(d_qf, cqf.size()) == cqf && host(d_qw, cqw.size()) == cqw, "segments: idx_prepare's query codes and weights");
    // the scores of the rows, whole and per segment
    float *d_st = zeros<float>((size_t) R * MK), *d_so = zeros<float>((size_t) R * MK);
    idx_scores(d_qf, d_qw, d_cpos, R, ih, top_k, rows, MK, d_st, MK, nullptr);
    for (int sg = 0; sg < ns; ++sg) {
        const int r0 = segs[sg].row0;
        idx_scores(d_qf + (size_t) r0 * ih * kIdxDim, d_qw + (size_t) r0 * ih, d_cpos + r0, nr[sg], ih, top_k, one[sg], MK,
                   d_so + (size_t) r0 * MK, MK, nullptr);
    }
    cudaDeviceSynchronize();
    expect(same(d_st, d_so, (size_t) R * MK * 4), "segments: idx_scores");
    // the attention over the chosen keys
    int32_t* d_sel = zeros<int32_t>((size_t) R * top_k);
    idx_topk(d_st, MK, d_cpos, R, top_k, MK, d_sel, nullptr, nullptr);
    float* d_q = dev(rnd((size_t) R * heads * D, -1, 1, 140));
    float *d_ot = zeros<float>((size_t) R * heads * D), *d_oo = zeros<float>((size_t) R * heads * D);
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, top_k, MK));
    const float scale = 1.0f / 16.0f;
    sdsa_attend(d_q, (int64_t) heads * D, d_cpos, d_sel, R, heads, top_k, scale, rows, MK, scr, d_ot, nullptr);
    for (int sg = 0; sg < ns; ++sg) {
        const int r0 = segs[sg].row0;
        sdsa_attend(d_q + (size_t) r0 * heads * D, (int64_t) heads * D, d_cpos + r0, d_sel + (size_t) r0 * top_k, nr[sg], heads, top_k,
                    scale, one[sg], MK, scr, d_oo + (size_t) r0 * heads * D, nullptr);
    }
    cudaDeviceSynchronize();
    expect(same(d_ot, d_oo, (size_t) R * heads * D * 4), "segments: sdsa_attend");
    for (int sg = 0; sg < ns; ++sg)
        for (void* q : {(void*) one[sg].kv, (void*) one[sg].idx, (void*) tab[sg].kv, (void*) tab[sg].idx}) cudaFree(q);
    for (void* q : {(void*) rows.segs, (void*) rows.caches, (void*) d_kn, (void*) d_kb, (void*) d_ckv, (void*) d_ckw, (void*) d_ciq,
                    (void*) d_cpos, (void*) d_qf, (void*) d_qw, (void*) d_st, (void*) d_so, (void*) d_sel, (void*) d_q, (void*) d_ot,
                    (void*) d_oo, scr})
        cudaFree(q);
}

// Several slots in one DeltaProduct call: every result is bitwise what the one-slot calls give each slot alone.
void test_gdp_segments() {
    const GdpShape s;
    const int ns = 3, R = 6, nr[ns] = {1, 3, 2};
    const int64_t cols = s.conv_cols(), ld = cols + 96, abw = (int64_t) s.heads * (1 + s.n), sf = (int64_t) s.heads * kGdpV * kGdpK;
    const int64_t cs = (int64_t) (s.conv - 1) * cols, ov = (int64_t) s.heads * kGdpV;
    auto proj = rnd((size_t) R * ld, -1, 1, 150), ab = rnd((size_t) R * abw, -1, 1, 151);
    auto w = rnd((size_t) cols * s.conv, -0.5f, 0.5f, 152), a_log = rnd(s.heads, -1, 0.5f, 153), dt = rnd(s.heads, -0.5f, 0.5f, 154);
    float *d_proj = dev(proj), *d_w = dev(w), *d_alog = dev(a_log), *d_dt = dev(dt);
    std::vector<Seg> segs(ns);
    std::vector<float*> t_conv(ns), t_state(ns), t_out(ns), o_conv(ns), o_state(ns), o_out(ns), o_conv2(ns);
    int row0 = 0;
    for (int i = 0; i < ns; ++i) {
        segs[i] = {row0, nr[i]};
        row0 += nr[i];
        const auto cst = rnd((size_t) cs, -1, 1, 160 + i), st = rnd((size_t) sf, -0.3f, 0.3f, 170 + i);
        t_conv[i] = dev(cst);
        o_conv[i] = dev(cst);
        o_conv2[i] = dev(cst);
        t_state[i] = dev(st);
        o_state[i] = dev(st);
        t_out[i] = zeros<float>((size_t) sf);
        o_out[i] = zeros<float>((size_t) sf);
    }
    GdpSlots slots;
    slots.segs = dev(segs);
    slots.conv_state = dev(t_conv);
    slots.state = dev(t_state);
    slots.state_out = dev(t_out);
    slots.nseg = ns;
    slots.max_rows = 3;
    float *c_t = zeros<float>((size_t) R * cols), *c_o = zeros<float>((size_t) R * cols);
    float *ab_t = dev(ab), *ab_o = dev(ab);
    float *y_t = zeros<float>((size_t) R * ov), *y_o = zeros<float>((size_t) R * ov);
    gdp_conv(d_proj, ld, d_w, slots, R, s, c_t, nullptr);
    gdp_prep(c_t, ab_t, abw, d_alog, d_dt, R, s, nullptr);
    gdp_scan(c_t, ab_t, abw, slots, R, s, y_t, nullptr);
    GdpSlots keep = slots;
    keep.conv_state = dev(o_conv2);   // a second copy of the convolution states to commit on
    gdp_conv_commit(d_proj, ld, keep, R, s, nullptr);
    for (int i = 0; i < ns; ++i) {
        const int r0 = segs[i].row0;
        gdp_conv(d_proj + (size_t) r0 * ld, ld, d_w, o_conv[i], nr[i], s, c_o + (size_t) r0 * cols, nullptr);
        gdp_prep(c_o + (size_t) r0 * cols, ab_o + (size_t) r0 * abw, abw, d_alog, d_dt, nr[i], s, nullptr);
        gdp_scan(c_o + (size_t) r0 * cols, ab_o + (size_t) r0 * abw, abw, o_state[i], o_out[i], nr[i], s, y_o + (size_t) r0 * ov, nullptr);
    }
    // the one-slot commit of each slot, on a copy of its convolution state
    std::vector<float*> one_conv(ns);
    for (int i = 0; i < ns; ++i) {
        const auto cst = rnd((size_t) cs, -1, 1, 160 + i);
        one_conv[i] = dev(cst);
        gdp_conv_commit(d_proj + (size_t) segs[i].row0 * ld, ld, 0, one_conv[i], 1, nr[i], s, nullptr);
    }
    cudaDeviceSynchronize();
    auto same = [](const float* a, const float* b, size_t n) { return host(a, n) == host(b, n); };
    expect(same(c_t, c_o, (size_t) R * cols), "gdp segments: gdp_conv");
    expect(same(ab_t, ab_o, (size_t) R * abw), "gdp segments: gdp_prep");
    expect(same(y_t, y_o, (size_t) R * ov), "gdp segments: gdp_scan outputs");
    bool st = true, cm = true;
    for (int i = 0; i < ns; ++i) {
        st = st && same(t_out[i], o_out[i], (size_t) sf);
        cm = cm && same(o_conv2[i], one_conv[i], (size_t) cs);
    }
    expect(st, "gdp segments: gdp_scan states");
    expect(cm, "gdp segments: gdp_conv_commit");
    for (int i = 0; i < ns; ++i)
        for (void* q : {(void*) t_conv[i], (void*) t_state[i], (void*) t_out[i], (void*) o_conv[i], (void*) o_state[i], (void*) o_out[i],
                        (void*) o_conv2[i], (void*) one_conv[i]})
            cudaFree(q);
    for (void* q : {(void*) d_proj, (void*) d_w, (void*) d_alog, (void*) d_dt, (void*) slots.segs, (void*) slots.conv_state,
                    (void*) slots.state, (void*) slots.state_out, (void*) keep.conv_state, (void*) c_t, (void*) c_o, (void*) ab_t,
                    (void*) ab_o, (void*) y_t, (void*) y_o})
        cudaFree(q);
}

// A window's records without the prepared convolution rows: the rows again from the recorded inputs (the convolution of
// them from the state before the window, and the same norms beside a scratch copy of the decay inputs) are the ones the window
// made, and every partly kept window scans them to the state the records gave. A one-row window kept in place leaves the
// state and the convolution state the recorded one did.
void test_gdp_replay() {
    const GdpShape s;
    const int R = 16;
    const int64_t cols = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), sf = (int64_t) s.heads * kGdpV * kGdpK;
    const int64_t cs = (int64_t) (s.conv - 1) * cols, ov = (int64_t) s.heads * kGdpV;
    auto in = rnd((size_t) R * cols, -1, 1, 300), ab = rnd((size_t) R * abw, -1, 1, 301), junk = rnd((size_t) R * abw, -3, 3, 302);
    auto w = rnd((size_t) cols * s.conv, -0.5f, 0.5f, 303), a_log = rnd(s.heads, -1, 0.5f, 304), dt = rnd(s.heads, -0.5f, 0.5f, 305);
    auto cst = rnd((size_t) cs, -1, 1, 306), st = rnd((size_t) sf, -0.3f, 0.3f, 307);
    float *d_in = dev(in), *d_w = dev(w), *d_alog = dev(a_log), *d_dt = dev(dt), *d_cst = dev(cst), *d_st = dev(st);
    float *conv_w = zeros<float>((size_t) R * cols), *ab_w = dev(ab), *y_w = zeros<float>((size_t) R * ov);
    float *st_win = zeros<float>((size_t) sf);
    gdp_conv(d_in, cols, d_w, d_cst, R, s, conv_w, nullptr);
    gdp_prep(conv_w, ab_w, abw, d_alog, d_dt, R, s, nullptr);
    gdp_scan(conv_w, ab_w, abw, d_st, st_win, R, s, y_w, nullptr);
    float *conv_r = zeros<float>((size_t) R * cols), *ab_junk = dev(junk);
    gdp_conv(d_in, cols, d_w, d_cst, R, s, conv_r, nullptr);
    gdp_prep(conv_r, ab_junk, abw, d_alog, d_dt, R, s, nullptr);
    cudaDeviceSynchronize();
    expect(host(conv_w, (size_t) R * cols) == host(conv_r, (size_t) R * cols), "gdp replay: the prepared rows again");
    for (int n : {1, 2, 7, 15, 16}) {
        float *o_rec = zeros<float>((size_t) sf), *o_new = zeros<float>((size_t) sf);
        gdp_scan(conv_w, ab_w, abw, d_st, o_rec, n, s, nullptr, nullptr);
        gdp_scan(conv_r, ab_w, abw, d_st, o_new, n, s, nullptr, nullptr);
        cudaDeviceSynchronize();
        expect(host(o_rec, (size_t) sf) == host(o_new, (size_t) sf), "gdp replay: the state of the kept rows");
        if (n == R) expect(host(o_new, (size_t) sf) == host(st_win, (size_t) sf), "gdp replay: all rows are the window's state");
        cudaFree(o_rec);
        cudaFree(o_new);
    }
    // one row kept in place (the convolution, its commit, the norms, the scan onto the state) against the recorded window
    {
        float *conv_a = zeros<float>((size_t) cols), *conv_b = zeros<float>((size_t) cols);
        float *ab_a = dev(ab), *ab_b = dev(ab);
        float *st_a = dev(st), *st_b = zeros<float>((size_t) sf), *cs_a = dev(cst), *cs_b = dev(cst);
        gdp_conv(d_in, cols, d_w, cs_a, 1, s, conv_a, nullptr);   // in place: the convolution state moves on at once
        gdp_conv_commit(d_in, cols, 0, cs_a, 1, 1, s, nullptr);
        gdp_prep(conv_a, ab_a, abw, d_alog, d_dt, 1, s, nullptr);
        gdp_scan(conv_a, ab_a, abw, st_a, st_a, 1, s, nullptr, nullptr);
        gdp_conv(d_in, cols, d_w, cs_b, 1, s, conv_b, nullptr);   // recorded: the state is set aside, moved on when kept
        gdp_prep(conv_b, ab_b, abw, d_alog, d_dt, 1, s, nullptr);
        gdp_scan(conv_b, ab_b, abw, d_st, st_b, 1, s, nullptr, nullptr);
        gdp_conv_commit(d_in, cols, (int64_t) R * cols, cs_b, 1, 1, s, nullptr);
        cudaDeviceSynchronize();
        expect(host(st_a, (size_t) sf) == host(st_b, (size_t) sf), "gdp replay: one row in place, the state");
        expect(host(cs_a, (size_t) cs) == host(cs_b, (size_t) cs), "gdp replay: one row in place, the convolution state");
        for (void* q : {(void*) conv_a, (void*) conv_b, (void*) ab_a, (void*) ab_b, (void*) st_a, (void*) st_b, (void*) cs_a, (void*) cs_b})
            cudaFree(q);
    }
    for (void* q : {(void*) d_in, (void*) d_w, (void*) d_alog, (void*) d_dt, (void*) d_cst, (void*) d_st, (void*) conv_w, (void*) ab_w,
                    (void*) y_w, (void*) st_win, (void*) conv_r, (void*) ab_junk})
        cudaFree(q);
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}

uint16_t half_bits(float f) {   // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int e = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (sign | r);
}

// The Q4_0 block of 32 values by the reference quantizer: the signed value of largest magnitude (the first on a tie) sets
// d = max / -8, and a code is min(15, int(x / d + 8.5)); the low nibbles take values 0..15, the high ones 16..31.
void q4_0_reference(const float* x, uint8_t* out) {
    float amax = 0, mx = 0;
    for (int l = 0; l < 32; ++l)
        if (amax < std::fabs(x[l])) {
            amax = std::fabs(x[l]);
            mx = x[l];
        }
    const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h = half_bits(d);
    out[0] = (uint8_t) (h & 255);
    out[1] = (uint8_t) (h >> 8);
    for (int l = 0; l < 16; ++l) {
        const int x0 = std::min(15, (int) (x[l] * id + 8.5f)), x1 = std::min(15, (int) (x[l + 16] * id + 8.5f));
        out[2 + l] = (uint8_t) (x0 | (x1 << 4));
    }
}

// An MXFP8 matrix [rows][K] (blocks of 128: four UE8M0 scales, then 128 E4M3 codes), random except for the cases a
// quantizer gets wrong: a zero block, a tie between the largest and the smallest value, the largest value in the last
// lane, the scale bytes 0 and 255 and the NaN codes.
std::vector<uint8_t> mx8_rows(int rows, int K, unsigned seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> w((size_t) rows * (K / 128) * 132);
    for (size_t i = 0; i < w.size(); ++i) {
        const size_t o = i % 132;
        const uint32_t r = g();
        w[i] = o < 4 ? (uint8_t) (96 + r % 48) : (uint8_t) (((r >> 8) % 0x7e) | ((r >> 20) & 0x80));
    }
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * (K / 128) + b) * 132;
            const int c = (r + b) % 7;
            if (c == 1) std::memset(blk + 4, 0, 32);                       // a zero block
            if (c == 2 || c == 6) {                                        // a tie of +x and -x, either first
                std::memset(blk + 4, 0x08, 32);
                blk[4 + 3] = c == 2 ? 0x48 : 0xc8;
                blk[4 + 9] = c == 2 ? 0xc8 : 0x48;
            }
            if (c == 3) blk[4 + 64 + 31] = 0x7d;                           // the largest value in the last lane
            if (c == 4) { blk[1] = 0; blk[2] = 255; }                      // the scale bytes 0 and 255
            if (c == 5) { blk[4 + 40] = 0x7f; blk[4 + 41] = 0xff; }        // the NaN codes
        }
    return w;
}

void test_draft_head() {
    for (const auto& [rows, K] : {std::pair<int, int>{1, 128}, {5, 256}, {40, 3072}, {3, 1024}}) {
        const std::vector<uint8_t> w = mx8_rows(rows, K, 11u + (unsigned) rows);
        std::vector<uint8_t> ref((size_t) rows * (K / 32) * 18);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < K / 32; ++j) {
                const uint8_t* blk = w.data() + ((size_t) r * (K / 128) + j / 4) * 132;
                const uint32_t u = blk[j & 3];
                const float scale = u == 255 ? 0.0f : (float) std::ldexp(1.0, (int) u - 127);
                float x[32];
                for (int l = 0; l < 32; ++l) {
                    const uint8_t code = blk[4 + (j & 3) * 32 + l];
                    const float v = (code & 0x7f) == 0x7f ? 0.0f : e4m3(code) * scale;   // a NaN code reads as zero
                    x[l] = std::isfinite(v) ? v : 0.0f;
                }
                q4_0_reference(x, ref.data() + ((size_t) r * (K / 32) + j) * 18);
            }
        uint8_t* d_w = dev(w);
        uint8_t* d_q = zeros<uint8_t>(ref.size());
        mx8_to_q4_0(d_w, d_q, rows, K, nullptr);
        const std::vector<uint8_t> got = host(d_q, ref.size());
        size_t bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += got[i] != ref[i];
        std::printf("mx8_to_q4_0 %d x %d: %zu of %zu bytes differ from the reference\n", rows, K, bad, ref.size());
        expect(bad == 0, "mx8_to_q4_0 bytes");
        cudaFree(d_w);
        cudaFree(d_q);
    }
    // the output head's geometry: a 4096-row slice of real width repeated over the vocabulary, one conversion timed
    const int V = 262144, K = 3072, slice = 4096;
    const std::vector<uint8_t> w = mx8_rows(slice, K, 5);
    const size_t row_bytes = (size_t) (K / 128) * 132, q_row = (size_t) (K / 32) * 18;
    uint8_t *d_w = nullptr, *d_q = nullptr;
    if (cudaMalloc(&d_w, (size_t) V * row_bytes) != cudaSuccess || cudaMalloc(&d_q, (size_t) V * q_row) != cudaSuccess) {
        std::printf("mx8_to_q4_0 head: skipped (no room for the %d-row head)\n", V);
        cudaGetLastError();
        cudaFree(d_w);
        return;
    }
    for (int r = 0; r < V; r += slice) cudaMemcpy(d_w + (size_t) r * row_bytes, w.data(), w.size(), cudaMemcpyHostToDevice);
    const double us = time_us([&] { mx8_to_q4_0(d_w, d_q, V, K, nullptr); }, 5);
    const std::vector<uint8_t> got = host(d_q + (size_t) (V - slice) * q_row, (size_t) slice * q_row);
    std::vector<uint8_t> first = host(d_q, (size_t) slice * q_row);
    expect(got == first, "mx8_to_q4_0 head: the repeated slices convert alike");
    std::printf("mx8_to_q4_0 head %d x %d: %.0f us, %.0f GB/s over %.0f MB read and %.0f MB written\n", V, K, us,
                ((double) V * (row_bytes + q_row)) / us * 1e-3, (double) V * row_bytes * 1e-6, (double) V * q_row * 1e-6);
    cudaFree(d_w);
    cudaFree(d_q);
}

void test_nvfp4_convert() {
    namespace bk = basalt::kernels;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    bk::wgemm::plan_device(0);
    constexpr int64_t R = 18432, K = 3072;
    const size_t mx_row = (size_t) (K / 128) * 132;
    std::mt19937 rng(404);
    std::vector<uint8_t> mx((size_t) R * mx_row);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t b = 0; b < K / 128; ++b) {
            uint8_t* p = mx.data() + (size_t) r * mx_row + (size_t) b * 132;
            for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (123 + (rng() % 5));
            for (int k = 0; k < 128; ++k) {
                uint8_t c = (uint8_t) (rng() & 0xFF);
                if ((c & 0x7F) == 0x7F) c = 0;
                p[4 + k] = c;
            }
        }
    uint8_t *d_mx = dev(mx), *d_fp4 = zeros<uint8_t>(bk::nvfp4p::bytes(R, K));
    float* d_sc = zeros<float>(1);
    bk::nvfp4p::from_mx8(d_mx, R, K, d_fp4, d_sc, nullptr);
    auto x = rnd((size_t) 16 * K, -1, 1, 405);
    float *d_x = dev(x), *d_y_mx = zeros<float>((size_t) 16 * R), *d_y_fp4 = zeros<float>((size_t) 16 * R);
    void* d_xq = zeros<uint8_t>((size_t) 16 * (K / 32) * 36);
    void* d_act = zeros<uint8_t>(bk::wgemm::act_bytes(K));
    bk::wgemm::Call c;
    c.fmt = bk::wgemm::Format::Nvfp4;
    c.K = K;
    c.n = 1;
    c.m[0].w = d_fp4;
    c.m[0].rows = R;
    c.m[0].scale = d_sc;
    c.m[0].y = d_y_fp4;
    c.m[0].ld_y = R;
    size_t pf = 0, tk = 0;
    bk::wgemm::workspace_need(c, pf, tk);
    bk::wgemm::Workspace ws;
    ws.partial = pf ? zeros<float>(pf) : nullptr;
    ws.tickets = tk ? zeros<int32_t>(tk) : nullptr;
    ws.partial_floats = pf;
    ws.tickets_n = tk;
    for (int T : {1, 4, 8, 16}) {
        bk::native_quantize_q8_1(d_x, d_xq, (int) K, T, st);
        bk::native_mxfp8_mmvq(d_mx, d_xq, d_y_mx, (int) K, (int) R, T, st);
        bk::wgemm::pack(d_x, K, K, T, d_act, st);
        bk::wgemm::gemm(c, d_act, T, ws, st);
        cudaStreamSynchronize(st);
        const auto ym = host(d_y_mx, (size_t) T * R), yf = host(d_y_fp4, (size_t) T * R);
        double num = 0, den = 0;
        for (size_t i = 0; i < ym.size(); ++i) {
            const double d = (double) yf[i] - (double) ym[i];
            num += d * d;
            den += (double) ym[i] * ym[i];
        }
        const double l2 = std::sqrt(num / std::max(den, 1e-12));
        expect(l2 < 0.12, "nvfp4p::from_mx8 + wgemm matches mxfp8 within 4-bit quant error");
        const double us_mx = time_us([&] {
            bk::native_quantize_q8_1(d_x, d_xq, (int) K, T, st);
            bk::native_mxfp8_mmvq(d_mx, d_xq, d_y_mx, (int) K, (int) R, T, st);
        }, 10);
        const double us_fp4 = time_us([&] {
            bk::wgemm::pack(d_x, K, K, T, d_act, st);
            bk::wgemm::gemm(c, d_act, T, ws, st);
        }, 10);
        std::printf("bench GDP %lldx%lld T=%2d: MXFP8 %.1f us vs NVFP4 %.1f us (%.2fx, rel_l2=%.4f)\n",
                    (long long) R, (long long) K, T, us_mx, us_fp4, us_mx / us_fp4, l2);
    }
    // Check fp4_dense prefill path too (T = 16)
    void* d_pact = zeros<uint8_t>(basalt::prefill::fp4_dense::act_bytes(16, K));
    float* d_pgs = zeros<float>(16);
    basalt::prefill::fp4_dense::quantize(d_x, 16, K, K, d_pact, d_pgs, st);
    basalt::prefill::fp4_dense::product(d_fp4, d_sc, R, K, d_pact, d_pgs, 16, d_y_fp4, R, false, st);
    cudaStreamSynchronize(st);
    const auto ym = host(d_y_mx, (size_t) 16 * R), yp = host(d_y_fp4, (size_t) 16 * R);
    double num = 0, den = 0;
    for (size_t i = 0; i < ym.size(); ++i) {
        const double d = (double) yp[i] - (double) ym[i];
        num += d * d;
        den += (double) ym[i] * ym[i];
    }
    expect(std::sqrt(num / std::max(den, 1e-12)) < 0.16, "fp4_dense matches mxfp8 within W4A4 quant error");
    // Check bf16_to_mx8 and nvfp4p::from_bf16 on lat_down (768x3072) and lat_up (3072x768)
    for (auto [LR, LK] : std::vector<std::pair<int64_t, int64_t>>{{768, 3072}, {3072, 768}}) {
        auto wf = rnd((size_t) LR * LK, -1, 1, 409);
        std::vector<uint16_t> wb(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &wf[i], 4);
            wb[i] = (uint16_t) (u >> 16);
        }
        uint16_t* d_wb = dev(wb);
        uint8_t* d_lmx = zeros<uint8_t>((size_t) LR * (LK / 128) * 132);
        uint8_t* d_lfp4 = zeros<uint8_t>(bk::nvfp4p::bytes(LR, LK));
        float* d_lsc = zeros<float>(1);
        bf16_to_mx8(d_wb, d_lmx, LR, LK, st);
        bk::nvfp4p::from_bf16(d_wb, LR, LK, d_lfp4, d_lsc, st);
        float *d_yb = zeros<float>((size_t) 16 * LR), *d_ym = zeros<float>((size_t) 16 * LR), *d_yf = zeros<float>((size_t) 16 * LR);
        bk::wgemm::Call lc;
        lc.fmt = bk::wgemm::Format::Nvfp4;
        lc.K = LK;
        lc.n = 1;
        lc.m[0] = {d_lfp4, LR, d_lsc, d_yf, LR};
        size_t lpf = 0, ltk = 0;
        bk::wgemm::workspace_need(lc, lpf, ltk);
        bk::wgemm::Workspace lws{lpf ? zeros<float>(lpf) : nullptr, ltk ? zeros<int32_t>(ltk) : nullptr, lpf, ltk};
        for (int T : {4, 8}) {
            bk::bf16_gemv_fp32_mmvf_multi(d_x, LK, d_wb, d_yb, LR, LK, LR, T, st);
            bk::native_quantize_q8_1(d_x, d_xq, (int) LK, T, st);
            bk::native_mxfp8_mmvq(d_lmx, d_xq, d_ym, (int) LK, (int) LR, T, st);
            bk::wgemm::pack(d_x, LK, LK, T, d_act, st);
            bk::wgemm::gemm(lc, d_act, T, lws, st);
            cudaStreamSynchronize(st);
            const auto yb = host(d_yb, (size_t) T * LR), ym2 = host(d_ym, (size_t) T * LR), yf2 = host(d_yf, (size_t) T * LR);
            auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
                double n = 0, d = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double diff = (double) a[i] - (double) b[i];
                    n += diff * diff;
                    d += (double) b[i] * b[i];
                }
                return std::sqrt(n / std::max(d, 1e-12));
            };
            const double r_mx = rel(ym2, yb), r_fp4 = rel(yf2, yb);
            expect(r_mx < 0.03, "bf16_to_mx8 matches bf16 within MXFP8 error");
            expect(r_fp4 < 0.12, "nvfp4p::from_bf16 matches bf16 within NVFP4 error");
            const double us_b = time_us([&] { bk::bf16_gemv_fp32_mmvf_multi(d_x, LK, d_wb, d_yb, LR, LK, LR, T, st); }, 20);
            const double us_m = time_us([&] {
                bk::native_quantize_q8_1(d_x, d_xq, (int) LK, T, st);
                bk::native_mxfp8_mmvq(d_lmx, d_xq, d_ym, (int) LK, (int) LR, T, st);
            }, 20);
            const double us_f = time_us([&] {
                bk::wgemm::pack(d_x, LK, LK, T, d_act, st);
                bk::wgemm::gemm(lc, d_act, T, lws, st);
            }, 20);
            std::printf("bench LAT %lldx%lld T=%2d: BF16 %.1f us | MX8 %.1f us (%.2fx, l2=%.4f) | FP4 %.1f us (%.2fx, l2=%.4f)\n",
                        (long long) LR, (long long) LK, T, us_b, us_m, us_b / us_m, r_mx, us_f, us_b / us_f, r_fp4);
        }
        for (void* p : {(void*) d_wb, (void*) d_lmx, (void*) d_lfp4, (void*) d_lsc, (void*) d_yb, (void*) d_ym, (void*) d_yf,
                        (void*) lws.partial, (void*) lws.tickets})
            if (p) cudaFree(p);
    }
    cudaStreamDestroy(st);
    for (void* p : {(void*) d_mx, (void*) d_fp4, (void*) d_sc, (void*) d_x, (void*) d_y_mx, (void*) d_y_fp4, d_xq, d_act,
                    (void*) ws.partial, (void*) ws.tickets, d_pact, (void*) d_pgs})
        if (p) cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_residual();
        test_gdp();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_topk_split();
        test_segments();
        test_gdp_segments();
        test_gdp_replay();
        test_vision();
        test_draft_head();
        test_nvfp4_convert();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
