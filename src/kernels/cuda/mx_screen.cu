// src/kernels/cuda/mx_screen.cu - see include/basalt/kernels/mx_screen.hpp.
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

// One thread per 32-weight group: the group's MXFP8 values fitted into the copy.
template <int N_IN>
__global__ void mx_screen_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * NB) return;
    const int64_t row = row0 + i / NB;
    const int g = (int) (i % NB);
    const uint8_t* blk = head + (size_t) row * (N_IN / 128) * kMxBlock + (size_t) (g / 4) * kMxBlock;
    const float d = mxmma::ue8m0_f32(blk[g % 4]);
    const uint8_t* q = blk + 4 + 32 * (g % 4);
    float w[32];
    for (int l = 0; l < 32; l += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[l] | ((uint32_t) q[l + 1] << 8));
        const __half2 v = *reinterpret_cast<const __half2*>(&h2);
        w[l] = d * __low2float(v);
        w[l + 1] = d * __high2float(v);
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN, bool MAPPED>
__global__ void __launch_bounds__(128) mx_screen_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                              const px::X81* __restrict__ x, int n_rows,
                                                              const int32_t* __restrict__ map, float2* __restrict__ cand,
                                                              float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, MAPPED>(sh, (int) blockIdx.x, wq, sc, x, n_rows, map, cand, part);
}

constexpr int kCap = px::kMaxCand;   // 64: a multiple of 16

struct Picked {   // the scratch past the tiles': the listed rows, their approximate and exact scores, their count
    int list[kCap];
    float lp[kCap], ex[kCap];
    int count;
    float prob;
};

// The rows near the best approximate score, padded with the first listed row to a multiple of 16.
template <bool MAPPED>
__global__ void __launch_bounds__(512) mx_screen_collect_kernel(int n_tiles, const float2* __restrict__ cand,
                                                                const int32_t* __restrict__ map, Picked* __restrict__ out,
                                                                int32_t* __restrict__ out_id) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    if (threadIdx.x == 0) f.cnt = 0;
    const int n = px::collect<MAPPED, true>(f, n_tiles, map, cand, out_id, &out->prob);
    const int tid = threadIdx.x;
    if (tid < kCap) {
        out->list[tid] = n == 0 ? 0 : f.list[tid < n ? tid : 0];
        out->lp[tid] = tid < n ? f.lp[tid] : 0.0f;
    }
    if (tid == 0) out->count = n;
}

template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_pick_kernel(int n_tiles, const float2* __restrict__ part,
                                                            const int32_t* __restrict__ map, Picked* __restrict__ in,
                                                            int32_t* __restrict__ out_id, float* __restrict__ out_prob,
                                                            float* __restrict__ out_logprob) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    const int n = in->count, lane = threadIdx.x;
    for (int c = lane; c < n; c += 32) {
        f.list[c] = in->list[c];
        f.lp[c] = in->lp[c];
        f.ex[c] = in->ex[c];
    }
    __syncwarp();
    if (n > 0) px::pick<MAPPED, true>(f, n, n_tiles, map, part, out_id, &in->prob);
    __syncwarp();
    if (lane == 0 && out_prob) *out_prob = in->prob;
    if (lane == 0 && out_logprob) *out_logprob = logf(in->prob);
}

// mx_screen_pick_kernel for one shard of a vocab-sharded head: the shard's MxScreenPartial (pick_partial), or an empty
// shard's {0, -inf, -inf, 0} when every row is masked.
template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_pick_partial_kernel(int n_tiles, const float2* __restrict__ part,
                                                                    const int32_t* __restrict__ map,
                                                                    const Picked* __restrict__ in,
                                                                    MxScreenPartial* __restrict__ out) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    const int n = in->count, lane = threadIdx.x;
    for (int c = lane; c < n; c += 32) {
        f.list[c] = in->list[c];
        f.lp[c] = in->lp[c];
        f.ex[c] = in->ex[c];
    }
    __syncwarp();
    int4* o = reinterpret_cast<int4*>(out);
    if (n > 0) px::pick_partial<MAPPED>(f, n, n_tiles, map, part, o);
    else if (lane == 0) *o = make_int4(0, (int) 0xff800000, (int) 0xff800000, 0);
}

void check_width(int n_in, const char* what) {
    if (!mx_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t picked_at(int64_t n_rows) { return (px::scratch_bytes(n_rows) + 255) / 256 * 256; }
size_t multi_picked_at(int64_t n_rows, int ncols) {
    return ((size_t) ncols * px::scratch_bytes(n_rows) + 255) / 256 * 256;
}

template <int N_IN, bool MAPPED, int NCOLS>
__global__ void __launch_bounds__(128) mx_screen_score_multi_kernel(const uint4* __restrict__ wq,
                                                                    const uint32_t* __restrict__ sc,
                                                                    const px::X81* __restrict__ x, int n_rows,
                                                                    int n_tiles, const int32_t* __restrict__ map,
                                                                    float2* __restrict__ cand,
                                                                    float2* __restrict__ part) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128 && NCOLS >= 1 && NCOLS <= 8);
    __shared__ int xi[NCOLS][N_IN / 4];
    __shared__ float xs[NCOLS][NB], xdd[NCOLS][NB];
    __shared__ float red[NCOLS][4][32];
    const int tile = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    const int row = tile * 32 + lane;
    const int32_t id = (MAPPED && row < n_rows) ? __ldg(map + row) : 0;
    pdl_wait();
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) {
        const px::X81* xc = x + (size_t) col * NB;
        for (int i = tid; i < N_IN / 4; i += 128) xi[col][i] = reinterpret_cast<const int*>(xc[i / 8].qs)[i % 8];
        if (tid < NB) {
            const int* q = reinterpret_cast<const int*>(xc[tid].qs);
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
            const float d8 = __low2float(xc[tid].ds);
            xdd[col][tid] = d8;
            xs[col][tid] = d8 * (float) sum;
        }
    }
    __syncthreads();
    float acc[NCOLS] = {};
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
#pragma unroll
            for (int col = 0; col < NCOLS; ++col) {
                int P = 0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint32_t v = ww[2 * h + c];
                    const int4 x0 = *reinterpret_cast<const int4*>(&xi[col][g * 8 + c * 4]);
                    P = DP4A((int) (v & 0x03030303u), x0.x, P);
                    P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                    P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                    P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
                }
                acc[col] += sg * (xdd[col][g] * (float) P - 1.5f * xs[col][g]);
            }
        }
    }
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) red[col][warp][lane] = acc[col];
    __syncthreads();
    for (int col = warp; col < NCOLS; col += 4) {
        float v = red[col][0][lane] + red[col][1][lane] + red[col][2][lane] + red[col][3][lane];
        if (row >= n_rows || id < 0) v = __int_as_float(0xff800000);
        float m = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float e = v > __int_as_float(0xff800000) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) part[(size_t) col * n_tiles + tile] = make_float2(m, e);
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) cand[((size_t) col * n_tiles + tile) * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = __int_as_float(0xff800000);
        }
    }
}

template <bool MAPPED>
__global__ void __launch_bounds__(512) mx_screen_collect_multi_kernel(int n_tiles, const float2* __restrict__ cand,
                                                                      const int32_t* __restrict__ map,
                                                                      int* __restrict__ list, float* __restrict__ lp,
                                                                      int* __restrict__ count, float* __restrict__ prob,
                                                                      int32_t* __restrict__ out_id) {
    __shared__ px::Final f;
    pdl_wait();
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (tid == 0) f.cnt = 0;
    const int n = px::collect<MAPPED, true>(f, n_tiles, map, cand + (size_t) c * n_tiles * px::kPer, out_id + c, prob + c);
    if (tid < kCap) {
        list[(size_t) c * kCap + tid] = n == 0 ? 0 : f.list[tid < n ? tid : 0];
        lp[(size_t) c * kCap + tid] = tid < n ? f.lp[tid] : 0.0f;
    }
    if (tid == 0) count[c] = n;
    pdl_launch_dependents();
}

template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_pick_multi_kernel(int n_tiles, const float2* __restrict__ part,
                                                                  const int32_t* __restrict__ map,
                                                                  const int* __restrict__ list,
                                                                  const float* __restrict__ lp,
                                                                  const float* __restrict__ ex,
                                                                  const int* __restrict__ count,
                                                                  float* __restrict__ prob,
                                                                  int32_t* __restrict__ out_id,
                                                                  float* __restrict__ out_prob,
                                                                  float* __restrict__ out_logprob) {
    __shared__ px::Final f;
    pdl_wait();
    const int c = (int) blockIdx.x, lane = (int) threadIdx.x;
    const int n = count[c];
    for (int i = lane; i < n; i += 32) {
        f.list[i] = list[(size_t) c * kCap + i];
        f.lp[i] = lp[(size_t) c * kCap + i];
        f.ex[i] = ex[(size_t) c * kCap + i];
    }
    __syncwarp();
    if (n > 0) px::pick<MAPPED, true>(f, n, n_tiles, map, part + (size_t) c * n_tiles, out_id + c, prob + c);
    __syncwarp();
    if (lane == 0 && out_prob) out_prob[c] = prob[c];
    if (lane == 0 && out_logprob) out_logprob[c] = logf(prob[c]);
    pdl_launch_dependents();
}

template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_topk_multi_kernel(int n_tiles, int top_k,
                                                                  const float2* __restrict__ part,
                                                                  const int32_t* __restrict__ map,
                                                                  const int* __restrict__ list,
                                                                  const float* __restrict__ lp,
                                                                  const float* __restrict__ ex,
                                                                  const int* __restrict__ count,
                                                                  float* __restrict__ lp_out) {
    __shared__ int s_id[kCap];
    __shared__ float s_lp[kCap];
    __shared__ float s_ex[kCap];
    pdl_wait();
    const int c = (int) blockIdx.x, lane = (int) threadIdx.x;
    const int n = min(count[c], kCap);
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    for (int i = lane; i < n; i += 32) {
        const int row = list[(size_t) c * kCap + i];
        const int id = MAPPED ? (map[row] < 0 ? 0 : map[row]) : row;
        const float ev = ex[(size_t) c * kCap + i];
        s_id[i] = id;
        s_lp[i] = lp[(size_t) c * kCap + i];
        s_ex[i] = ev;
        if (ev > bv) bv = ev;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, o));

    float sum = 0.0f;
    const float2* pt = part + (size_t) c * n_tiles;
    for (int t = lane; t < n_tiles; t += 32) {
        const float2 p = __ldcg(&pt[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int i = lane; i < n; i += 32) sum += __expf(s_ex[i] - bv) - __expf(s_lp[i] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    sum = fmaxf(sum, 1.0f);
    const float lse = (n > 0 && isfinite(bv)) ? (bv + logf(sum)) : 0.0f;

    float* out = lp_out + (size_t) c * kLogprobStride;
    if (lane == 0) {
        out[0] = (n > 0 && isfinite(bv)) ? (bv - lse) : ninf;
        out[1] = lse;
    }
    const int kmax = min(top_k, kLogprobMaxTop);
    for (int k = 0; k < kmax; ++k) {
        float best_v = ninf;
        int best_id = 0x7fffffff;
        int best_idx = -1;
        for (int i = lane; i < n; i += 32) {
            const float v = s_ex[i];
            const int id = s_id[i];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
                best_idx = i;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
            const int oidx = __shfl_xor_sync(0xffffffffu, best_idx, o);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
                best_idx = oidx;
            }
        }
        if (lane == 0) {
            if (best_idx >= 0 && best_v > ninf) {
                s_ex[best_idx] = ninf;
                out[2 + 2 * k] = __int_as_float(best_id);
                out[3 + 2 * k] = best_v - lse;
            } else {
                out[2 + 2 * k] = __int_as_float(-1);
                out[3 + 2 * k] = ninf;
            }
        }
        __syncwarp();
    }
    pdl_launch_dependents();
}

}  // namespace

bool mx_screen_supported(int n_in) noexcept { return n_in == 3072 || n_in == 2048 || n_in == 4096; }

size_t mx_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t mx_screen_scratch_bytes(int64_t n_rows) { return picked_at(n_rows) + sizeof(Picked); }

size_t mx_screen_multi_scratch_bytes(int64_t n_rows, int ncols) {
    if (ncols <= 1) return mx_screen_scratch_bytes(n_rows);
    const size_t c = (size_t) ncols;
    const size_t arrays = c * kCap * (sizeof(int) + 2 * sizeof(float)) + c * (sizeof(int) + sizeof(float));
    return multi_picked_at(n_rows, ncols) + ((arrays + 255) & ~(size_t) 255);
}

namespace {
void pack(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n * (n_in / 32) + 127) / 128);
    const uint8_t* h = (const uint8_t*) head_mxfp8;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048) mx_screen_pack_kernel<2048><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else if (n_in == 3072) mx_screen_pack_kernel<3072><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else mx_screen_pack_kernel<4096><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
}
}  // namespace

void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "mx_screen_pack");
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    pack(head_mxfp8, n_in, n_rows, 0, n_rows, screen, s);
    check("mx_screen_pack");
}

void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream) {
    check_width(n_in, "mx_screen_pack_rows");
    if (n <= 0) return;
    pack(head_mxfp8, n_in, n_rows, row0, n, screen, (cudaStream_t) stream);
    check("mx_screen_pack_rows");
}

namespace {
template <int N_IN, bool MAPPED>
void launch_top1(const uint4* wq, const uint32_t* sc, const void* head, const void* x_q8_1, int n_in, int64_t n_rows,
                 const int32_t* map, float2* cand, float2* part, Picked* pk, int32_t* out_id, float* out_prob,
                 float* out_logprob, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    launch_pdl(mx_screen_score_kernel<N_IN, MAPPED>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1,
               (int) n_rows, map, cand, part);
    launch_pdl(mx_screen_collect_kernel<MAPPED>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, map, pk, out_id);
    native_mxfp8_mmvq_rows(head, x_q8_1, n_in, pk->list, &pk->count, kCap, 1, pk->ex, s);
    launch_pdl(mx_screen_pick_kernel<MAPPED>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, map, pk, out_id, out_prob,
               out_logprob);
}
template <int N_IN, bool MAPPED>
void launch_partial(const uint4* wq, const uint32_t* sc, const void* head, const void* x_q8_1, int n_in, int64_t n_rows,
                    const int32_t* map, float2* cand, float2* part, Picked* pk, MxScreenPartial* out, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    launch_pdl(mx_screen_score_kernel<N_IN, MAPPED>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1,
               (int) n_rows, map, cand, part);
    // an all-masked shard's id goes to the partial's (the pick kernel then writes the whole partial)
    launch_pdl(mx_screen_collect_kernel<MAPPED>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, map, pk, &out->id);
    native_mxfp8_mmvq_rows(head, x_q8_1, n_in, pk->list, &pk->count, kCap, 1, pk->ex, s);
    launch_pdl(mx_screen_pick_partial_kernel<MAPPED>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, map,
               (const Picked*) pk, out);
}

}  // namespace

void mx_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream) {
    check_width(n_in, "mx_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_rows) * px::kPer;
    Picked* pk = (Picked*) ((char*) scratch + picked_at(n_rows));
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_TOP1(N, M) launch_top1<N, M>(wq, sc, head_mxfp8, x_q8_1, n_in, n_rows, map, cand, part, pk, out_id, out_prob, out_logprob, s)
    if (map) {
        if (n_in == 2048) MX_TOP1(2048, true);
        else if (n_in == 3072) MX_TOP1(3072, true);
        else MX_TOP1(4096, true);
    } else {
        if (n_in == 2048) MX_TOP1(2048, false);
        else if (n_in == 3072) MX_TOP1(3072, false);
        else MX_TOP1(4096, false);
    }
#undef MX_TOP1
    check("mx_screen_top1");
}

void mx_screen_top1_partial(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                            const int32_t* map, void* scratch, MxScreenPartial* out_partial, void* stream) {
    check_width(n_in, "mx_screen_top1_partial");
    const cudaStream_t s = (cudaStream_t) stream;
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_rows) * px::kPer;
    Picked* pk = (Picked*) ((char*) scratch + picked_at(n_rows));
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_PART(N, M) launch_partial<N, M>(wq, sc, head_mxfp8, x_q8_1, n_in, n_rows, map, cand, part, pk, out_partial, s)
    if (map) {
        if (n_in == 2048) MX_PART(2048, true);
        else if (n_in == 3072) MX_PART(3072, true);
        else MX_PART(4096, true);
    } else {
        if (n_in == 2048) MX_PART(2048, false);
        else if (n_in == 3072) MX_PART(3072, false);
        else MX_PART(4096, false);
    }
#undef MX_PART
    check("mx_screen_top1_partial");
}

namespace {
template <int N_IN, bool MAPPED, int NCOLS>
void launch_top1_multi(const uint4* wq, const uint32_t* sc, const void* head, const void* x_q8_1, int n_in,
                       int64_t n_rows, const int32_t* map, void* scratch, int32_t* out_id, float* out_prob,
                       float* out_logprob, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) NCOLS * tiles * px::kPer;
    char* p = (char*) scratch + multi_picked_at(n_rows, NCOLS);
    int* list = (int*) p;
    p += (size_t) NCOLS * kCap * sizeof(int);
    float* lp = (float*) p;
    p += (size_t) NCOLS * kCap * sizeof(float);
    float* ex = (float*) p;
    p += (size_t) NCOLS * kCap * sizeof(float);
    int* count = (int*) p;
    p += (size_t) NCOLS * sizeof(int);
    float* prob = (float*) p;
    launch_pdl(mx_screen_score_multi_kernel<N_IN, MAPPED, NCOLS>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc,
               (const px::X81*) x_q8_1, (int) n_rows, tiles, map, cand, part);
    launch_pdl(mx_screen_collect_multi_kernel<MAPPED>, dim3((unsigned) NCOLS), dim3(512), 0, s, tiles,
               (const float2*) cand, map, list, lp, count, prob, out_id);
    native_mxfp8_mmvq_rows(head, x_q8_1, n_in, list, count, kCap, NCOLS, ex, s);
    launch_pdl(mx_screen_pick_multi_kernel<MAPPED>, dim3((unsigned) NCOLS), dim3(32), 0, s, tiles,
               (const float2*) part, map, list, lp, ex, count, prob, out_id, out_prob, out_logprob);
}

template <int N_IN, bool MAPPED, int NCOLS>
void launch_topk_multi(const uint4* wq, const uint32_t* sc, const void* head, const void* x_q8_1, int n_in,
                       int64_t n_rows, int top_k, const int32_t* map, void* scratch, float* lp_out, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) NCOLS * tiles * px::kPer;
    char* p = (char*) scratch + multi_picked_at(n_rows, NCOLS);
    int* list = (int*) p;
    p += (size_t) NCOLS * kCap * sizeof(int);
    float* lp = (float*) p;
    p += (size_t) NCOLS * kCap * sizeof(float);
    float* ex = (float*) p;
    p += (size_t) NCOLS * kCap * sizeof(float);
    int* count = (int*) p;
    p += (size_t) NCOLS * sizeof(int);
    float* prob = (float*) p;
    launch_pdl(mx_screen_score_multi_kernel<N_IN, MAPPED, NCOLS>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc,
               (const px::X81*) x_q8_1, (int) n_rows, tiles, map, cand, part);
    launch_pdl(mx_screen_collect_multi_kernel<MAPPED>, dim3((unsigned) NCOLS), dim3(512), 0, s, tiles,
               (const float2*) cand, map, list, lp, count, prob, reinterpret_cast<int32_t*>(prob));
    native_mxfp8_mmvq_rows(head, x_q8_1, n_in, list, count, kCap, NCOLS, ex, s);
    launch_pdl(mx_screen_topk_multi_kernel<MAPPED>, dim3((unsigned) NCOLS), dim3(32), 0, s, tiles, top_k,
               (const float2*) part, map, list, lp, ex, count, lp_out);
}
}  // namespace

void mx_screen_top1_multi(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                          int ncols, const int32_t* map, void* scratch, int32_t* out_id, float* out_prob,
                          float* out_logprob, void* stream) {
    if (ncols <= 0) return;
    if (ncols == 1) {
        mx_screen_top1(screen, head_mxfp8, x_q8_1, n_in, n_rows, map, scratch, out_id, out_prob, out_logprob, stream);
        return;
    }
    check_width(n_in, "mx_screen_top1_multi");
    if (ncols > 8) {
        basalt::log::error("basalt", "mx_screen_top1_multi: ncols=%d exceeds 8", ncols);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_TOP1_M(N, M, C) \
    launch_top1_multi<N, M, C>(wq, sc, head_mxfp8, x_q8_1, n_in, n_rows, map, scratch, out_id, out_prob, out_logprob, s)
#define MX_TOP1_MC(N, M)                 \
    do {                                 \
        switch (ncols) {                 \
        case 2: MX_TOP1_M(N, M, 2); break; \
        case 3: MX_TOP1_M(N, M, 3); break; \
        case 4: MX_TOP1_M(N, M, 4); break; \
        case 5: MX_TOP1_M(N, M, 5); break; \
        case 6: MX_TOP1_M(N, M, 6); break; \
        case 7: MX_TOP1_M(N, M, 7); break; \
        default: MX_TOP1_M(N, M, 8); break; \
        }                                \
    } while (0)
    if (map) {
        if (n_in == 2048) MX_TOP1_MC(2048, true);
        else if (n_in == 3072) MX_TOP1_MC(3072, true);
        else MX_TOP1_MC(4096, true);
    } else {
        if (n_in == 2048) MX_TOP1_MC(2048, false);
        else if (n_in == 3072) MX_TOP1_MC(3072, false);
        else MX_TOP1_MC(4096, false);
    }
#undef MX_TOP1_MC
#undef MX_TOP1_M
    check("mx_screen_top1_multi");
}

void mx_screen_top32_multi(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                           int ncols, int top_k, const int32_t* map, void* scratch, float* lp_out, void* stream) {
    if (ncols <= 0 || top_k <= 0) return;
    check_width(n_in, "mx_screen_top32_multi");
    const cudaStream_t s = (cudaStream_t) stream;
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
    const size_t x_col_bytes = (size_t) (n_in / 32) * sizeof(px::X81);
    for (int off = 0; off < ncols; off += 8) {
        const int c = (ncols - off) < 8 ? (ncols - off) : 8;
        const void* xc = (const char*) x_q8_1 + (size_t) off * x_col_bytes;
        float* lpo = lp_out + (size_t) off * kLogprobStride;
#define MX_TOPK_M(N, M, C) \
    launch_topk_multi<N, M, C>(wq, sc, head_mxfp8, xc, n_in, n_rows, top_k, map, scratch, lpo, s)
#define MX_TOPK_MC(N, M)                 \
    do {                                 \
        switch (c) {                     \
        case 1: MX_TOPK_M(N, M, 1); break; \
        case 2: MX_TOPK_M(N, M, 2); break; \
        case 3: MX_TOPK_M(N, M, 3); break; \
        case 4: MX_TOPK_M(N, M, 4); break; \
        case 5: MX_TOPK_M(N, M, 5); break; \
        case 6: MX_TOPK_M(N, M, 6); break; \
        case 7: MX_TOPK_M(N, M, 7); break; \
        default: MX_TOPK_M(N, M, 8); break; \
        }                                \
    } while (0)
        if (map) {
            if (n_in == 2048) MX_TOPK_MC(2048, true);
            else if (n_in == 3072) MX_TOPK_MC(3072, true);
            else MX_TOPK_MC(4096, true);
        } else {
            if (n_in == 2048) MX_TOPK_MC(2048, false);
            else if (n_in == 3072) MX_TOPK_MC(3072, false);
            else MX_TOPK_MC(4096, false);
        }
#undef MX_TOPK_MC
#undef MX_TOPK_M
    }
    check("mx_screen_top32_multi");
}

}  // namespace basalt::kernels
