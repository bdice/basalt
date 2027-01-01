// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/throw.hpp"
#include "../../../kernels/cuda/sm_count_cache.hpp"
#include "q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kStepRowsFrom = 256;   // rows from which stream_step runs a block a row
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <int Width>
__device__ __forceinline__ void step(const StepArgs& a, int r, int slice) {
    // A full slice has the same number of values on every lane. Only a partial slice needs bounds tests.
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    static_assert(Width % (kSplit * kThreads) == 0);
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][per];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < per; ++k)
            nrm[j][k] = j < a.reads && (full || threadIdx.x + k * kThreads < n) ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (!full && threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = (full || threadIdx.x + k * kThreads < n);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    cg::cluster_group cl = cg::this_cluster();
    // Every destination must have started before its first remote write. Send this
    // slice to each block once so all its warps can sum the slices locally.
    cl.sync();
    if (threadIdx.x < kSplit) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        *cl.map_shared_rank(slice_sum + slice, threadIdx.x) = t;
    }
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

template <int Width>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    step<Width>(a, blockIdx.y, blockIdx.x);
}

// A short write with Q8_1 on the final read. Keep the slices and sum order of step<3072>,
// but evaluate the gates across lanes and overlap cluster arrival with the local work.
template <int Reads>
__device__ __forceinline__ void step_narrow(const StepArgs& a, int r, int sl) {
    static_assert(Reads == 1 || Reads == 2);
    static_assert(kStreams == 3 && kSplit == 8 && kThreads == 128);
    constexpr int W = 3072, per = W / (kSplit * kThreads);
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x & 31, tt = threadIdx.x;
    const int base = sl * (W / kSplit) + tt;
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];

    cg::cluster_group cl = cg::this_cluster();
    auto started = cl.barrier_arrive();
    // Lanes 0..3 write, 4..7 retain, 8..11 and 12..15 read. The fourth lane of each group
    // repeats a valid load. Only the first three feed the shuffles.
    const int kset = (lane >> 2) & 3, member = lane & 3;
    const float* source = kset < 2 ? (kset == 0 ? a.write : a.retain)
                                   : (kset == 2 ? a.read[0].logit : a.read[Reads - 1].logit);
    const float gate = source[member == 3 ? 0 : member];
    float norm[Reads][per], f[Reads][kStreams], wr[kStreams], ret[kStreams];
#pragma unroll
    for (int j = 0; j < Reads; ++j)
#pragma unroll
        for (int k = 0; k < per; ++k) norm[j][k] = a.read[j].norm[base + k * kThreads];
    const float sig = sigmoidf(kset == 1 ? -gate : gate);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * __shfl_sync(all, sig, s);
        ret[s] = 1.0f - a.max_forget * __shfl_sync(all, sig, 4 + s);
#pragma unroll
        for (int j = 0; j < Reads; ++j) f[j][s] = __shfl_sync(all, sig, 8 + 4 * j + s);
    }
    bk::pdl_wait();
    const int row = r * W;
    float* stream = a.streams + row * kStreams;
    float values[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + k * kThreads;
        float u = a.update[row + i];
        if (a.update2) u += a.update2[row + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float x = stream[s * W + i];
            x = x * ret[s] + u * wr[s];
            stream[s * W + i] = x;
            values[s][k] = x;
        }
    }
    bk::pdl_launch_dependents();
    float out[Reads][per], ss[2] = {};
#pragma unroll
    for (int k = 0; k < per; ++k)
#pragma unroll
        for (int j = 0; j < Reads; ++j) {
            float t = 0.f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) t += f[j][s] * values[s][k];
            out[j][k] = t;
            ss[j] += t * t;
        }
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
        for (int j = 0; j < Reads; ++j) ss[j] += __shfl_xor_sync(all, ss[j], d);

    // The split barrier guarantees remote blocks exist. The local barrier
    // publishes all four warp sums before the send to each destination.
    cl.barrier_wait(static_cast<decltype(started)&&>(started));
    if (lane == 0) part[tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt < kSplit) {
        float2 t = make_float2(0.f, 0.f);
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) {
            t.x += part[w].x;
            if constexpr (Reads == 2) t.y += part[w].y;
        }
        *cl.map_shared_rank(slice_sum + sl, tt) = t;
    }
    cl.sync();
    float tot[Reads] = {};
#pragma unroll
    for (int b = 0; b < kSplit; ++b) {
        tot[0] += slice_sum[b].x;
        if constexpr (Reads == 2) tot[1] += slice_sum[b].y;
    }
#pragma unroll
    for (int j = 0; j < Reads; ++j) {
        const float inv = 1.f / sqrtf(tot[j] / (float) W + a.eps);
#pragma unroll
        for (int k = 0; k < per; ++k) {
            const int i = base + k * kThreads;
            const float y = out[j][k] * inv * norm[j][k];
            a.read[j].out[row + i] = y;
            if (j == Reads - 1) q8_1_put(y, static_cast<Q81*>(a.read[j].out_q) + r * (W / 32), i);
        }
    }
}

template <int Reads>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_narrow_kernel(const StepArgs a) {
    step_narrow<Reads>(a, blockIdx.y, blockIdx.x);
}

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
template <bool MX>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < (MX ? 1 : 2); ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            const size_t col = (size_t) r * W + i;
            if constexpr (MX) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_bf16) {
                // Each projection rounds the normed value directly, before it leaves the register.
                const uint16_t hi = bk::bf16_from_f32(y);
                rd.out_bf16[col] = hi;
                if (rd.out_bf16_lo) {
                    const float hf = __uint_as_float((uint32_t) hi << 16);
                    rd.out_bf16_lo[col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(y, hf)));
                }
                if (rd.out_mx) prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_mx) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out) {
                rd.out[col] = y;
                if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            }
        }
    }
}

__device__ __forceinline__ void put_block_v4(float4 y, void* planes, int r, int rows, int W, int iv, int lane) {
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float sc;
    const uint8_t sb = prefill::mxfp8::block_scale(amax, sc);
    const uint16_t p0 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(y.x * sc, y.y * sc), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(y.z * sc, y.w * sc), __NV_SATFINITE, __NV_E4M3);
    auto* codes = static_cast<uint8_t*>(planes);
    *reinterpret_cast<uint32_t*>(codes + (size_t) r * W + (size_t) iv * 4) = (uint32_t) p0 | ((uint32_t) p1 << 16);
    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        auto* scales = codes + prefill::mxfp8::scale_off(rows, W);
        *reinterpret_cast<uint32_t*>(scales + (size_t) r * (W >> 5) + ((size_t) iv >> 3)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Vectorized 4-wide block-per-row step (256 threads = 8 warps = 1 warp/slice) for W in {3072, 4096} without q8_1.
// Lane L owns 4 consecutive virtual threads (4*L + 0..3) of slice sl: accumulates 4 independent ss lanes in k order,
// mirrors original XOR 16,8,4 via XOR 4,2,1 and XOR 2,1 via (x+z)+(y+w), then sums lanes 0,8,16,24 in order.
// Bit-exact against step_kernel / step_rows_kernel while using float4/uint2/uint32_t coalesced memory ops, hoisted
// gate sigmoids, and a single CTA barrier for the norm reduction.
__device__ __forceinline__ float4 load_bf16x4(const uint16_t* p, int iv) {
    const uint2 v = reinterpret_cast<const uint2*>(p)[iv];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
__device__ __forceinline__ void store_bf16x4(uint16_t* p, int iv, float4 f) {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(f.z, f.w);
    reinterpret_cast<uint2*>(p)[iv] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <int Per, bool MX, bool BF16Streams = false, bool BF16Upd = false>
__global__ void __launch_bounds__(kSplit * 32) step_rows_v4_kernel(const StepArgs a) {
    constexpr int W = kSplit * 128 * Per;
    constexpr int kSliceVecs = 32 * Per;
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[MX ? 1 : 2][kStreams];
    __shared__ float2 slice_sum[kSplit];
    const int tid = threadIdx.x;
    if (tid < kStreams) {
        if (a.write) {
            s_wr[tid] = 2.0f * sigmoidf(a.write[tid]);
            s_ret[tid] = 1.0f - a.max_forget * sigmoidf(-a.retain[tid]);
        }
        s_f[0][tid] = 0 < a.reads ? sigmoidf(a.read[0].logit[tid]) : 0.f;
        if constexpr (!MX) s_f[1][tid] = 1 < a.reads ? sigmoidf(a.read[1].logit[tid]) : 0.f;
    }
    __syncthreads();
    bk::pdl_wait();
    const int r = blockIdx.x, sl = tid >> 5, lane = tid & 31;
    const int base_v = sl * kSliceVecs;
    float* x = a.streams + (size_t) r * kStreams * W;
    uint16_t* x16 = reinterpret_cast<uint16_t*>(a.streams) + (size_t) r * kStreams * W;
    float4 o[MX ? 1 : 2][Per];
    float4 ss = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool has_w = a.write != nullptr;
    const bool has_u2 = has_w && a.update2 != nullptr;
    const bool r0_live = a.reads > 0;
    const bool r1_live = !MX && a.reads > 1;
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        const int iv = base_v + k * 32 + lane;
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (has_w) {
            if constexpr (BF16Upd) u = load_bf16x4(reinterpret_cast<const uint16_t*>(a.update) + (size_t) r * W, iv);
            else u = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[iv];
            if (has_u2) {
                float4 u2;
                if constexpr (BF16Upd) u2 = load_bf16x4(reinterpret_cast<const uint16_t*>(a.update2) + (size_t) r * W, iv);
                else u2 = reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[iv];
                u.x += u2.x;
                u.y += u2.y;
                u.z += u2.z;
                u.w += u2.w;
            }
        }
        float4 t0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 t1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float4 xs;
            if constexpr (BF16Streams) xs = load_bf16x4(x16 + (size_t) s * W, iv);
            else xs = reinterpret_cast<const float4*>(x + (size_t) s * W)[iv];
            if (has_w) {
                const float rs = s_ret[s], ws = s_wr[s];
                xs.x = xs.x * rs + u.x * ws;
                xs.y = xs.y * rs + u.y * ws;
                xs.z = xs.z * rs + u.z * ws;
                xs.w = xs.w * rs + u.w * ws;
                if constexpr (BF16Streams) store_bf16x4(x16 + (size_t) s * W, iv, xs);
                else reinterpret_cast<float4*>(x + (size_t) s * W)[iv] = xs;
            }
            if (r0_live) {
                const float f0 = s_f[0][s];
                t0.x += f0 * xs.x;
                t0.y += f0 * xs.y;
                t0.z += f0 * xs.z;
                t0.w += f0 * xs.w;
            }
            if constexpr (!MX) {
                if (r1_live) {
                    const float f1 = s_f[1][s];
                    t1.x += f1 * xs.x;
                    t1.y += f1 * xs.y;
                    t1.z += f1 * xs.z;
                    t1.w += f1 * xs.w;
                }
            }
        }
        if (r0_live) {
            o[0][k] = t0;
            ss.x += t0.x * t0.x;
            ss.y += t0.y * t0.y;
            ss.z += t0.z * t0.z;
            ss.w += t0.w * t0.w;
        }
        if constexpr (!MX) {
            if (r1_live) o[1][k] = t1;
        }
    }
    bk::pdl_launch_dependents();
    if (!r0_live) return;
    auto reduce_slice = [](float4 s) -> float {
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s.x += __shfl_xor_sync(0xffffffffu, s.x, off);
            s.y += __shfl_xor_sync(0xffffffffu, s.y, off);
            s.z += __shfl_xor_sync(0xffffffffu, s.z, off);
            s.w += __shfl_xor_sync(0xffffffffu, s.w, off);
        }
        const float wsum = (s.x + s.z) + (s.y + s.w);
        const float p0 = wsum;
        const float p1 = __shfl_sync(0xffffffffu, wsum, 8);
        const float p2 = __shfl_sync(0xffffffffu, wsum, 16);
        const float p3 = __shfl_sync(0xffffffffu, wsum, 24);
        float t = 0.f;
        t += p0;
        t += p1;
        t += p2;
        t += p3;
        return t;
    };
    const float st0 = reduce_slice(ss);
    float st1 = 0.f;
    if constexpr (!MX) {
        // Defer the second norm until the update temporaries are dead, keeping the same k order.
        if (r1_live) {
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < Per; ++k) {
                const float4 t1 = o[1][k];
                s.x += t1.x * t1.x;
                s.y += t1.y * t1.y;
                s.z += t1.z * t1.z;
                s.w += t1.w * t1.w;
            }
            st1 = reduce_slice(s);
        }
    }
    if (lane == 0) slice_sum[sl] = make_float2(st0, st1);
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
#pragma unroll
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
    auto emit_bf16_lo = [](float y, uint16_t hi) -> uint16_t {
        const float hf = __uint_as_float((uint32_t) hi << 16);
        return __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(y, hf)));
    };
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4* nrm4 = reinterpret_cast<const float4*>(rd.norm);
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const int iv = base_v + k * 32 + lane;
            const float4 nrm = nrm4[iv];
            const float4 y = make_float4(o[j][k].x * inv[j] * nrm.x, o[j][k].y * inv[j] * nrm.y,
                                         o[j][k].z * inv[j] * nrm.z, o[j][k].w * inv[j] * nrm.w);
            if constexpr (MX) {
                put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out_bf16) {
                const uint16_t h0 = bk::bf16_from_f32(y.x);
                const uint16_t h1 = bk::bf16_from_f32(y.y);
                const uint16_t h2 = bk::bf16_from_f32(y.z);
                const uint16_t h3 = bk::bf16_from_f32(y.w);
                *reinterpret_cast<uint2*>(rd.out_bf16 + (size_t) r * W + (size_t) iv * 4) =
                    make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                if (rd.out_bf16_lo) {
                    const uint16_t l0 = emit_bf16_lo(y.x, h0);
                    const uint16_t l1 = emit_bf16_lo(y.y, h1);
                    const uint16_t l2 = emit_bf16_lo(y.z, h2);
                    const uint16_t l3 = emit_bf16_lo(y.w, h3);
                    *reinterpret_cast<uint2*>(rd.out_bf16_lo + (size_t) r * W + (size_t) iv * 4) =
                        make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
                if (rd.out_mx) put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out_mx) {
                put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out) {
                reinterpret_cast<float4*>(rd.out + (size_t) r * W)[iv] = y;
            }
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    if (y) y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) basalt::throw_runtime("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 relu2_q8_1: %s", cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        basalt::throw_runtime("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    bool special_out = false;
    bool any_q = false;
    bool aligned_v4 = (width == 3072 || width == 4096) &&
                      ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                      (!write || ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u &&
                                  (!update2 || (reinterpret_cast<uintptr_t>(update2) & 15u) == 0u)));
    for (int j = 0; j < n_reads; ++j) {
        if (reads[j].out_bf16_lo && !reads[j].out_bf16)
            basalt::throw_runtime("mistral5 stream_step: out_bf16_lo requires out_bf16");
        a.read[j] = reads[j];
        special_out = special_out || reads[j].out_bf16 || reads[j].out_bf16_lo || reads[j].out_mx;
        any_q = any_q || (reads[j].out_q != nullptr);
        aligned_v4 = aligned_v4 && ((reinterpret_cast<uintptr_t>(reads[j].norm) & 15u) == 0u) &&
                     (!reads[j].out || (reinterpret_cast<uintptr_t>(reads[j].out) & 15u) == 0u) &&
                     (!reads[j].out_bf16 || (reinterpret_cast<uintptr_t>(reads[j].out_bf16) & 7u) == 0u) &&
                     (!reads[j].out_bf16_lo || (reinterpret_cast<uintptr_t>(reads[j].out_bf16_lo) & 7u) == 0u) &&
                     (!reads[j].out_mx || (reinterpret_cast<uintptr_t>(reads[j].out_mx) & 3u) == 0u);
    }
    const bool use_rows = special_out || rows >= kStepRowsFrom;
    const bool mx_only = n_reads == 1 && reads[0].out_mx && !reads[0].out_bf16 && !reads[0].out_bf16_lo && !reads[0].out &&
                         !reads[0].out_q;
    if (use_rows && aligned_v4 && !any_q) {
        if (width == 3072) {
            if (mx_only)
                bk::launch_pdl(step_rows_v4_kernel<3, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
            else
                bk::launch_pdl(step_rows_v4_kernel<3, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
        } else {
            if (mx_only)
                bk::launch_pdl(step_rows_v4_kernel<4, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
            else
                bk::launch_pdl(step_rows_v4_kernel<4, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
        }
    } else if (mx_only)
        bk::launch_pdl(step_rows_kernel<true>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else if (use_rows)   // a block a row, the same sums in the same order
        bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else {
        // A cluster a row has the lower latency until its blocks outnumber the card's SMs about twice over, then they queue and
        // a block a row (the same sums in the same order, so the same bits) is the faster.
        int dev = 0;
        const bool have_dev = cudaGetDevice(&dev) == cudaSuccess;
        static bk::SmCountCache<> sms_cache;
        const int sms = have_dev ? sms_cache.get(dev, [](int d, int& out) {
            return cudaDeviceGetAttribute(&out, cudaDevAttrMultiProcessorCount, d) == cudaSuccess;
        }) : 0;
        const bool rows_sat = sms > 1 ? (int64_t) rows * kSplit > 2 * (int64_t) sms : rows >= 256;
        if (rows_sat)
            bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
        else {
            auto kernel = width == 3072 ? step_kernel<3072> : step_kernel<0>;
            static const bool narrow_on = [] {
                const char* e = std::getenv("MISTRAL5_STEP_NARROW");
                return !e || e[0] != '0';
            }();
            if (narrow_on && width == 3072 && rows <= 4 && write && retain) {
                if (n_reads == 1 && reads[0].out && reads[0].out_q)
                    kernel = step_narrow_kernel<1>;
                else if (n_reads == 2 && reads[0].out && !reads[0].out_q && reads[1].out && reads[1].out_q)
                    kernel = step_narrow_kernel<2>;
            }
            bk::launch_pdl(kernel, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step: %s", cudaGetErrorString(e));
}

namespace {

__device__ __forceinline__ size_t sf_idx_128x4_st(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

struct StepVec2Ext {
    const uint16_t* update_prev = nullptr;
    const float* write_prev = nullptr;
    const float* retain_prev = nullptr;
    void* h_base_out = nullptr;
    const float* h_base_read = nullptr;
    const float* h_base_retain = nullptr;
    bool h_base_bf16 = false;
    bool skip_store = false;
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    float ln_eps = 0.f;
    uint8_t* ln_mx_codes = nullptr;
    uint8_t* ln_mx_scales = nullptr;
};

__device__ __forceinline__ void emit_read_pair_vec2(const StreamRead& rd, int r, int p, int i, int W2, int lane,
                                                    int rows, float y0, float y1) {
    auto pack2 = [](float a0, float a1) -> uint32_t {
        const uint32_t lo = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a0));
        const uint32_t hi = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a1));
        return lo | (hi << 16);
    };
    if (rd.out) {
        reinterpret_cast<float2*>(rd.out)[(size_t) r * W2 + p] = make_float2(y0, y1);
    }
    if (rd.out_bf16) {
        if (rd.out_bf16_lo) {
            const __nv_bfloat16 h0 = __float2bfloat16_rn(y0);
            const __nv_bfloat16 h1 = __float2bfloat16_rn(y1);
            reinterpret_cast<uint32_t*>(rd.out_bf16)[(size_t) r * W2 + p] =
                (uint32_t) __bfloat16_as_ushort(h0) | ((uint32_t) __bfloat16_as_ushort(h1) << 16);
            reinterpret_cast<uint32_t*>(rd.out_bf16_lo)[(size_t) r * W2 + p] =
                pack2(y0 - __bfloat162float(h0), y1 - __bfloat162float(h1));
        } else {
            reinterpret_cast<uint32_t*>(rd.out_bf16)[(size_t) r * W2 + p] = pack2(y0, y1);
        }
    }
    uint8_t* mx_c = rd.out_mx_codes ? rd.out_mx_codes : static_cast<uint8_t*>(rd.out_mx);
    if (mx_c && rd.out_nv4) {
        // Bit-exact match to quantize_bf16_to_nvfp4_lt_kernel (ops.cu): 8 lanes x 2 elems = 16-elem vec16 block.
        const float v0 = __bfloat162float(__float2bfloat16_rn(y0));
        const float v1 = __bfloat162float(__float2bfloat16_rn(y1));
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        constexpr float kABoost = 8.0f;
        uint8_t s_code = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            const float s_want = fminf(amax * (kABoost / 6.0f), 448.0f);
            const uint32_t u = __float_as_uint(s_want);
            const int exp_f = (int) ((u >> 23) & 0xffu) - 127;
            const int mant_f = (int) (u & 0x7fffffu);
            int e = exp_f + 7;
            int m = (mant_f + (1 << 19)) >> 20;
            if (m == 8) { m = 0; ++e; }
            if (e <= 0) {
                s_code = (uint8_t) max(1, (int) lroundf(s_want * 512.0f));
            } else if (e >= 15) {
                s_code = 0x7eu;
            } else {
                s_code = (uint8_t) ((e << 3) | m);
            }
            const int se = (s_code >> 3) & 15, sm = s_code & 7;
            const float s_dec = (se == 0) ? ldexpf((float) sm, -9) : ldexpf((float) (8 + sm), se - 10);
            inv_s = kABoost / s_dec;
        }
        auto q_nib = [&](float v) -> uint8_t {
            const float q = v * inv_s;
            const float aq = fabsf(q);
            const uint8_t mag = (aq < 0.25f) ? 0u : (aq < 0.75f) ? 1u : (aq < 1.25f) ? 2u : (aq < 1.75f) ? 3u
                              : (aq < 2.5f) ? 4u : (aq < 3.5f) ? 5u : (aq < 5.0f) ? 6u : 7u;
            return (uint8_t) (mag | ((q < 0.0f && mag != 0u) ? 8u : 0u));
        };
        const uint8_t n0 = q_nib(v0);
        const uint8_t n1 = q_nib(v1);
        mx_c[(size_t) r * W2 + p] = (uint8_t) (n0 | (n1 << 4));
        if ((lane & 7) == 0) {
            const int kb16 = (W2 << 1) >> 4;
            rd.out_mx_scales[sf_idx_128x4_st(r, i >> 4, kb16)] = s_code;
        }
        return;
    }
    if (mx_c) {
        uint8_t* mx_s = rd.out_mx_codes
                            ? rd.out_mx_scales
                            : (mx_c + ((((size_t) rows * (size_t) (W2 << 1)) + 15u) & ~(size_t) 15u));
        float amax = fmaxf(fabsf(y0), fabsf(y1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        uint8_t sb = 0u;
        float scale_inv = 0.f;
        if (amax > 0.f) {
            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            int exp = (int) ((bits >> 23) & 0xffu);
            if (bits & 0x7fffffu) ++exp;
            if (exp < 0) exp = 0;
            if (exp > 254) exp = 254;
            sb = (uint8_t) exp;
            scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
        }
        const uint16_t c0 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(y0 * scale_inv, __NV_SATFINITE, __NV_E4M3));
        const uint16_t c1 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(y1 * scale_inv, __NV_SATFINITE, __NV_E4M3));
        reinterpret_cast<uint16_t*>(mx_c)[(size_t) r * W2 + p] = (uint16_t) (c0 | (c1 << 8));
        if ((lane & 15) == 0) {
            const size_t idx = (rd.out_mx_codes && rd.out_lt)
                                   ? sf_idx_128x4_st(r, i >> 5, (W2 << 1) >> 5)
                                   : ((size_t) r * ((W2 << 1) >> 5) + (i >> 5));
            mx_s[idx] = sb;
        }
    }
}

template <bool STREAMING>
__global__ void __launch_bounds__(512, 2) step_rows_bf16_vec2_kernel(const StepArgs a, int rows,
                                                                     const StepVec2Ext ext) {
    __shared__ float part[2][16];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, W2 = W >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* upd2 = reinterpret_cast<const uint32_t*>(a.update) + (size_t) r * W2;
    const uint32_t* upd2b = a.update2 ? (reinterpret_cast<const uint32_t*>(a.update2) + (size_t) r * W2) : nullptr;
    const uint32_t* upd2p = ext.update_prev ? (reinterpret_cast<const uint32_t*>(ext.update_prev) + (size_t) r * W2) : nullptr;
    uint32_t* x2 = reinterpret_cast<uint32_t*>(a.streams) + (size_t) r * kStreams * W2;

    float wr_p[kStreams], ret_p[kStreams];
    if (ext.write_prev) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr_p[s] = 2.0f * sigmoidf(ext.write_prev[s]);
            ret_p[s] = 1.0f - a.max_forget * sigmoidf(-ext.retain_prev[s]);
        }
    }
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    auto unpack2 = [](uint32_t u) -> float2 {
        return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    };
    auto pack2 = [](float a0, float a1) -> uint32_t {
        const uint32_t lo = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a0));
        const uint32_t hi = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a1));
        return lo | (hi << 16);
    };

    float hw[kStreams];
    if (ext.h_base_out) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
            hw[s] = sigmoidf(ext.h_base_read[s]) * (1.0f - a.max_forget * sigmoidf(-ext.h_base_retain[s]));
    }
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;

    auto ld_u32 = [](const uint32_t* ptr) -> uint32_t {
        if constexpr (STREAMING) return __ldcs(ptr);
        else return *ptr;
    };
    auto st_u32 = [](uint32_t* ptr, uint32_t v) {
        if constexpr (STREAMING) __stcs(ptr, v);
        else *ptr = v;
    };
    const bool do_write = (ext.write_prev != nullptr || a.write != nullptr) && !ext.skip_store;
    float2 o[2][3];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        float2 up = make_float2(0.f, 0.f);
        if (ext.write_prev) up = unpack2(ld_u32(upd2p + p));
        float2 u = make_float2(0.f, 0.f);
        if (a.write) {
            u = unpack2(ld_u32(upd2 + p));
            if (upd2b) {
                const float2 ub = unpack2(ld_u32(upd2b + p));
                u.x += ub.x;
                u.y += ub.y;
            }
        }
        float hx = 0.f, hy = 0.f;
        float tx0 = 0.f, ty0 = 0.f, tx1 = 0.f, ty1 = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float2 xs = unpack2(ld_u32(x2 + (size_t) s * W2 + p));
            if (ext.write_prev) {
                xs.x = xs.x * ret_p[s] + up.x * wr_p[s];
                xs.y = xs.y * ret_p[s] + up.y * wr_p[s];
            }
            if (a.write) {
                xs.x = xs.x * ret[s] + u.x * wr[s];
                xs.y = xs.y * ret[s] + u.y * wr[s];
            }
            if (do_write) st_u32(x2 + (size_t) s * W2 + p, pack2(xs.x, xs.y));
            if (ext.h_base_out) {
                hx += hw[s] * xs.x;
                hy += hw[s] * xs.y;
            }
            if (a.reads > 0) {
                tx0 += f[0][s] * xs.x;
                ty0 += f[0][s] * xs.y;
                if (a.reads > 1) {
                    tx1 += f[1][s] * xs.x;
                    ty1 += f[1][s] * xs.y;
                }
            }
        }
        if (ext.h_base_out) {
            if (ext.h_base_bf16)
                __stcs(reinterpret_cast<uint32_t*>(ext.h_base_out) + (size_t) r * W2 + p, pack2(hx, hy));
            else
                __stcs(reinterpret_cast<float2*>(ext.h_base_out) + (size_t) r * W2 + p, make_float2(hx, hy));
        }
        o[0][k] = make_float2(tx0, ty0);
        o[1][k] = make_float2(tx1, ty1);
        ss[0] += tx0 * tx0 + ty0 * ty0;
        ss[1] += tx1 * tx1 + ty1 * ty1;
    }
    if (a.reads == 0) {
        bk::pdl_launch_dependents();
        return;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], off);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], off);
    }
    if (lane == 0) {
        part[0][warp] = ss[0];
        part[1][warp] = ss[1];
    }
    __syncthreads();
    float inv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += part[j][w];
        inv[j] = rsqrtf(sum / (float) W + a.eps);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float2* nrm2 = reinterpret_cast<const float2*>(rd.norm);
        const bool do_ln = (j == a.reads - 1) && (ext.ln_mx_codes != nullptr) && (ext.ln_w != nullptr);
        float2 y_ln[3];
        float sum_y = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = k * 512 + tid;
            const int i = p << 1;
            const float2 nw = nrm2[p];
            const float y0 = o[j][k].x * inv[j] * nw.x;
            const float y1 = o[j][k].y * inv[j] * nw.y;
            emit_read_pair_vec2(rd, r, p, i, W2, lane, rows, y0, y1);
            if (do_ln) {
                y_ln[k] = make_float2(y0, y1);
                sum_y += y0 + y1;
            }
        }
        if (do_ln) {
            __syncthreads();
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_y += __shfl_xor_sync(0xffffffffu, sum_y, off);
            if (lane == 0) part[0][warp] = sum_y;
            __syncthreads();
            float mean = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) mean += part[0][w];
            mean /= (float) W;
            float vsq = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float d0 = y_ln[k].x - mean;
                const float d1 = y_ln[k].y - mean;
                vsq += d0 * d0 + d1 * d1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) vsq += __shfl_xor_sync(0xffffffffu, vsq, off);
            if (lane == 0) part[1][warp] = vsq;
            __syncthreads();
            float vsum = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) vsum += part[1][w];
            const float inv_std = rsqrtf(vsum / (float) W + ext.ln_eps);
            const float2* lnw2 = reinterpret_cast<const float2*>(ext.ln_w);
            const float2* lnb2 = reinterpret_cast<const float2*>(ext.ln_b);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int p = k * 512 + tid;
                const int i = p << 1;
                const float2 lw = lnw2[p];
                const float2 lb = lnb2[p];
                const float z0 = (y_ln[k].x - mean) * inv_std * lw.x + lb.x;
                const float z1 = (y_ln[k].y - mean) * inv_std * lw.y + lb.y;
                float amax = fmaxf(fabsf(z0), fabsf(z1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                uint8_t sb = 0u;
                float scale_inv = 0.f;
                if (amax > 0.f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int exp = (int) ((bits >> 23) & 0xffu);
                    if (bits & 0x7fffffu) ++exp;
                    if (exp < 0) exp = 0;
                    if (exp > 254) exp = 254;
                    sb = (uint8_t) exp;
                    scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
                }
                const uint16_t c0 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(z0 * scale_inv, __NV_SATFINITE, __NV_E4M3));
                const uint16_t c1 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(z1 * scale_inv, __NV_SATFINITE, __NV_E4M3));
                __stcs(reinterpret_cast<uint16_t*>(ext.ln_mx_codes) + (size_t) r * W2 + p, (uint16_t) (c0 | (c1 << 8)));
                if ((lane & 15) == 0)
                    ext.ln_mx_scales[sf_idx_128x4_st(r, i >> 5, W >> 5)] = sb;
            }
        }
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(512, 2) step_rows_deferred_bf16_vec2_kernel(const void* __restrict__ h_base,
                                                                              bool h_base_bf16,
                                                                              const uint16_t* __restrict__ update,
                                                                              const float* __restrict__ write,
                                                                              const StreamRead rd, float eps,
                                                                              int rows, int width) {
    __shared__ float part[16];
    bk::pdl_wait();
    const int r = blockIdx.x, W = width, W2 = W >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* upd2 = reinterpret_cast<const uint32_t*>(update) + (size_t) r * W2;
    auto unpack2 = [](uint32_t u) -> float2 {
        return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    };
    float cu = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) cu += sigmoidf(rd.logit[s]) * (2.0f * sigmoidf(write[s]));

    float2 o[3];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        const float2 h = h_base_bf16
                             ? unpack2(__ldcs(reinterpret_cast<const uint32_t*>(h_base) + (size_t) r * W2 + p))
                             : __ldcs(reinterpret_cast<const float2*>(h_base) + (size_t) r * W2 + p);
        const float2 u = unpack2(upd2[p]);
        const float ox = h.x + cu * u.x;
        const float oy = h.y + cu * u.y;
        o[k] = make_float2(ox, oy);
        ss += ox * ox + oy * oy;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) sum += part[w];
    const float inv = rsqrtf(sum / (float) W + eps);
    const float2* nrm2 = reinterpret_cast<const float2*>(rd.norm);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        const int i = p << 1;
        const float2 nw = nrm2[p];
        emit_read_pair_vec2(rd, r, p, i, W2, lane, rows, o[k].x * inv * nw.x, o[k].y * inv * nw.y);
    }
    bk::pdl_launch_dependents();
}

}  // namespace

void stream_step_bf16(uint16_t* streams, const void* update, bool update_bf16, const void* update2, const float* write,
                      const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                      int width, void* stream, const StreamStepExt* ext) {
    if (rows <= 0) return;
    if (width != 3072 || n_reads < 0 || n_reads > 2 || (write && !update))
        basalt::throw_runtime("mistral5 stream_step_bf16: invalid args");
    StepArgs a{reinterpret_cast<float*>(streams), static_cast<const float*>(update), static_cast<const float*>(update2),
               write, retain, max_forget, eps, width, n_reads, {}};
    bool vec2_ok = (!write || update_bf16) && (rows >= kStepRowsFrom);
    for (int j = 0; j < n_reads; ++j) {
        a.read[j] = reads[j];
        if (reads[j].out_q) vec2_ok = false;
    }
    const auto st = (cudaStream_t) stream;
    if (vec2_ok && (!write || update_bf16)) {
        StepVec2Ext vx{};
        if (ext) {
            vx.update_prev = static_cast<const uint16_t*>(ext->update_prev);
            vx.write_prev = ext->write_prev;
            vx.retain_prev = ext->retain_prev;
            vx.h_base_out = ext->h_base_out;
            vx.h_base_read = ext->h_base_read;
            vx.h_base_retain = ext->h_base_retain;
            vx.h_base_bf16 = ext->h_base_bf16;
            vx.skip_store = ext->skip_store;
            vx.ln_w = ext->ln_w;
            vx.ln_b = ext->ln_b;
            vx.ln_eps = ext->ln_eps;
            vx.ln_mx_codes = ext->ln_mx_codes;
            vx.ln_mx_scales = ext->ln_mx_scales;
        }
        if (rows >= 1024)
            bk::launch_pdl(step_rows_bf16_vec2_kernel<true>, dim3((unsigned) rows), dim3(512), 0, st, a, rows, vx);
        else
            bk::launch_pdl(step_rows_bf16_vec2_kernel<false>, dim3((unsigned) rows), dim3(512), 0, st, a, rows, vx);
    } else {
        const bool mx_only = n_reads == 1 && reads[0].out_mx && !reads[0].out_bf16 && !reads[0].out_bf16_lo &&
                             !reads[0].out && !reads[0].out_q;
        if (mx_only) {
            if (update_bf16) bk::launch_pdl(step_rows_v4_kernel<3, true, true, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, st, a);
            else bk::launch_pdl(step_rows_v4_kernel<3, true, true, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, st, a);
        } else {
            if (update_bf16) bk::launch_pdl(step_rows_v4_kernel<3, false, true, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, st, a);
            else bk::launch_pdl(step_rows_v4_kernel<3, false, true, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, st, a);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step_bf16: %s", cudaGetErrorString(e));
}

void stream_step_deferred_bf16(const void* h_base, bool h_base_bf16, const uint16_t* update, const float* write,
                               const StreamRead& read, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width != 3072) basalt::throw_runtime("mistral5 stream_step_deferred_bf16: width != 3072");
    bk::launch_pdl(step_rows_deferred_bf16_vec2_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   h_base, h_base_bf16, update, write, read, eps, rows, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step_deferred_bf16: %s", cudaGetErrorString(e));
}

namespace {

__global__ void __launch_bounds__(256) copy_rows_to_ptrs_kernel(const float* __restrict__ src,
                                                                float* const* __restrict__ dsts, int width) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* s = src + (size_t) r * width;
    float* d = dsts[r];
    if ((width & 3) == 0 && (((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
        const int w4 = width >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        float4* d4 = reinterpret_cast<float4*>(d);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
    }
}

}  // namespace

void copy_rows_to_ptrs(const float* src, float* const* dsts, int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    bk::launch_pdl(copy_rows_to_ptrs_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, src, dsts, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 copy_rows_to_ptrs: %s", cudaGetErrorString(e));
}

namespace {

// Self-contained per-row INT8-g32 layout for 3-stream E=3072 prefill residual streams:
// 3 * (3072 + 96*2) = 9,792 B/row vs 18,432 B/row BF16 (-46.9% DRAM traffic, 0 extra VRAM inside w.streams).
struct alignas(16) RowI8 {
    int8_t c[kStreams][3072];
    __half sc[kStreams][96];
};
static_assert(sizeof(RowI8) == 9792 && (sizeof(RowI8) % 16) == 0);

__device__ __forceinline__ void unpack_bf16_8(uint4 u, float out[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i + 0] = __uint_as_float((w[i] & 0xFFFFu) << 16);
        out[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint4 pack_bf16_8(const float v[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i + 0]));
        const uint32_t hi = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v[2 * i + 1]));
        w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void unpack_i8_8(uint2 q, float sc, float out[8]) {
    const uint32_t w0 = q.x, w1 = q.y;
    out[0] = (float) (int8_t) (w0 & 0xFFu) * sc;
    out[1] = (float) (int8_t) ((w0 >> 8) & 0xFFu) * sc;
    out[2] = (float) (int8_t) ((w0 >> 16) & 0xFFu) * sc;
    out[3] = (float) (int8_t) ((w0 >> 24) & 0xFFu) * sc;
    out[4] = (float) (int8_t) (w1 & 0xFFu) * sc;
    out[5] = (float) (int8_t) ((w1 >> 8) & 0xFFu) * sc;
    out[6] = (float) (int8_t) ((w1 >> 16) & 0xFFu) * sc;
    out[7] = (float) (int8_t) ((w1 >> 24) & 0xFFu) * sc;
}

__device__ __forceinline__ uint2 quant_i8_8(const float v[8], float inv_sc) {
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q0 = max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        const int q1 = max(-127, min(127, __float2int_rn(v[4 + i] * inv_sc)));
        w0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * i);
        w1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * i);
    }
    return make_uint2(w0, w1);
}

__global__ void __launch_bounds__(384, 3) embed_streams_i8_kernel(const uint16_t* __restrict__ table,
                                                                  const int32_t* __restrict__ tokens,
                                                                  RowI8* __restrict__ dst) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;   // 0..383
    const int g = tid >> 2;        // 0..95
    const int lane = tid & 31;
    const int base = tid << 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(table + (size_t) tokens[r] * 3072u);
    float v[8];
    unpack_bf16_8(src4[tid], v);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __half sc_h = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
    const uint2 q = quant_i8_8(v, inv_sc);
    RowI8* row = dst + r;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        __stcs(reinterpret_cast<uint2*>(row->c[s] + base), q);
        if ((lane & 3) == 0) __stcs(&row->sc[s][g], sc_h);
    }
}

__device__ __forceinline__ void emit_read_8(const StreamRead& rd, int r, int tid, int lane, int rows,
                                            const float y[8]) {
    constexpr int W = 3072;
    const int base = tid << 3;
    if (rd.out) {
        float4* o4 = reinterpret_cast<float4*>(rd.out + (size_t) r * W + base);
        o4[0] = make_float4(y[0], y[1], y[2], y[3]);
        o4[1] = make_float4(y[4], y[5], y[6], y[7]);
    }
    if (rd.out_bf16) {
        const uint4 b = pack_bf16_8(y);
        __stcs(reinterpret_cast<uint4*>(rd.out_bf16 + (size_t) r * W + base), b);
        if (rd.out_bf16_lo) {
            float hi[8], lo[8];
            unpack_bf16_8(b, hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) lo[i] = y[i] - hi[i];
            __stcs(reinterpret_cast<uint4*>(rd.out_bf16_lo + (size_t) r * W + base), pack_bf16_8(lo));
        }
    }
    uint8_t* mx_c = rd.out_mx_codes ? rd.out_mx_codes : static_cast<uint8_t*>(rd.out_mx);
    if (rd.out_nv4 && rd.out_mx_codes && rd.out_mx_scales) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        // 2 lanes x 8 elems = 16-elem NVFP4 block.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        constexpr float kABoost = 8.0f;
        uint8_t s_code = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            const float s_want = fminf(amax * (kABoost / 6.0f), 448.0f);
            const uint32_t u = __float_as_uint(s_want);
            const int exp_f = (int) ((u >> 23) & 0xffu) - 127;
            const int mant_f = (int) (u & 0x7fffffu);
            int e = exp_f + 7;
            int m = (mant_f + (1 << 19)) >> 20;
            if (m == 8) { m = 0; ++e; }
            if (e <= 0) s_code = (uint8_t) max(1, (int) lroundf(s_want * 512.0f));
            else if (e >= 15) s_code = 0x7eu;
            else s_code = (uint8_t) ((e << 3) | m);
            const int se = (s_code >> 3) & 15, sm = s_code & 7;
            const float s_dec = (se == 0) ? ldexpf((float) sm, -9) : ldexpf((float) (8 + sm), se - 10);
            inv_s = kABoost / s_dec;
        }
        auto q_nib = [&](float val) -> uint8_t {
            const float q = val * inv_s;
            const float aq = fabsf(q);
            const uint8_t mag = (aq < 0.25f) ? 0u : (aq < 0.75f) ? 1u : (aq < 1.25f) ? 2u : (aq < 1.75f) ? 3u
                              : (aq < 2.5f) ? 4u : (aq < 3.5f) ? 5u : (aq < 5.0f) ? 6u : 7u;
            return (uint8_t) (mag | ((q < 0.0f && mag != 0u) ? 8u : 0u));
        };
        uint32_t packed = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = (uint8_t) (q_nib(v[2 * i]) | (q_nib(v[2 * i + 1]) << 4));
            packed |= ((uint32_t) b) << (8 * i);
        }
        __stcs(reinterpret_cast<uint32_t*>(mx_c + (size_t) r * (W >> 1)) + tid, packed);
        if ((lane & 1) == 0) {
            rd.out_mx_scales[sf_idx_128x4_st(r, tid >> 1, W >> 4)] = s_code;
        }
        return;
    }
    if (mx_c) {
        uint8_t* mx_s = rd.out_mx_codes ? rd.out_mx_scales : (mx_c + ((((size_t) rows * W) + 15u) & ~(size_t) 15u));
        float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                           fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint8_t sb = 0u;
        float scale_inv = 0.f;
        if (amax > 0.f) {
            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            int exp = (int) ((bits >> 23) & 0xffu);
            if (bits & 0x7fffffu) ++exp;
            if (exp < 0) exp = 0;
            if (exp > 254) exp = 254;
            sb = (uint8_t) exp;
            scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
        }
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t c0 = (uint8_t) __nv_cvt_float_to_fp8(y[i] * scale_inv, __NV_SATFINITE, __NV_E4M3);
            const uint8_t c1 = (uint8_t) __nv_cvt_float_to_fp8(y[4 + i] * scale_inv, __NV_SATFINITE, __NV_E4M3);
            w0 |= ((uint32_t) c0) << (8 * i);
            w1 |= ((uint32_t) c1) << (8 * i);
        }
        __stcs(reinterpret_cast<uint2*>(mx_c + (size_t) r * W) + tid, make_uint2(w0, w1));
        if ((lane & 3) == 0) {
            const size_t idx = (rd.out_mx_codes && rd.out_lt) ? sf_idx_128x4_st(r, tid >> 2, W >> 5)
                                                              : ((size_t) r * (W >> 5) + (tid >> 2));
            mx_s[idx] = sb;
        }
    }
}

__global__ void __launch_bounds__(384, 2) step_rows_i8_g32_kernel(const StepArgs a, int rows,
                                                                  const StepVec2Ext ext) {
    __shared__ float part[2][12];
    bk::pdl_wait();
    constexpr int W = 3072;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;   // 0..383
    const int warp = tid >> 5;     // 0..11
    const int lane = tid & 31;
    const int g = tid >> 2;        // 0..95
    const int base = tid << 3;
    RowI8* row = reinterpret_cast<RowI8*>(a.streams) + r;

    float wr_p[kStreams], ret_p[kStreams];
    if (ext.write_prev) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr_p[s] = 2.0f * sigmoidf(ext.write_prev[s]);
            ret_p[s] = 1.0f - a.max_forget * sigmoidf(-ext.retain_prev[s]);
        }
    }
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float hw[kStreams];
    if (ext.h_base_out) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
            hw[s] = sigmoidf(ext.h_base_read[s]) * (1.0f - a.max_forget * sigmoidf(-ext.h_base_retain[s]));
    }
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;

    float up[8] = {}, u[8] = {};
    if (ext.write_prev) {
        const uint4* up4 = reinterpret_cast<const uint4*>(ext.update_prev + (size_t) r * W);
        unpack_bf16_8(__ldcs(up4 + tid), up);
    }
    if (a.write) {
        const uint4* u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.update) + (size_t) r * W);
        unpack_bf16_8(__ldcs(u4 + tid), u);
        if (a.update2) {
            float ub[8];
            const uint4* ub4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.update2) + (size_t) r * W);
            unpack_bf16_8(__ldcs(ub4 + tid), ub);
#pragma unroll
            for (int k = 0; k < 8; ++k) u[k] += ub[k];
        }
    }

    const bool do_write = (ext.write_prev != nullptr || a.write != nullptr) && !ext.skip_store;
    float hb[8] = {}, o0[8] = {}, o1[8] = {};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const uint2 q = __ldcs(reinterpret_cast<const uint2*>(row->c[s] + base));
        const float sc = __half2float(__ldcs(&row->sc[s][g]));
        float xs[8];
        unpack_i8_8(q, sc, xs);
        if (ext.write_prev) {
#pragma unroll
            for (int k = 0; k < 8; ++k) xs[k] = xs[k] * ret_p[s] + up[k] * wr_p[s];
        }
        if (a.write) {
#pragma unroll
            for (int k = 0; k < 8; ++k) xs[k] = xs[k] * ret[s] + u[k] * wr[s];
        }
        if (do_write) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(xs[0]), fabsf(xs[1])), fmaxf(fabsf(xs[2]), fabsf(xs[3]))),
                               fmaxf(fmaxf(fabsf(xs[4]), fabsf(xs[5])), fmaxf(fabsf(xs[6]), fabsf(xs[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const __half sc_h = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
            const float sc_f = __half2float(sc_h);
            const float inv_sc = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
            __stcs(reinterpret_cast<uint2*>(row->c[s] + base), quant_i8_8(xs, inv_sc));
            if ((lane & 3) == 0) __stcs(&row->sc[s][g], sc_h);
        }
        if (ext.h_base_out) {
#pragma unroll
            for (int k = 0; k < 8; ++k) hb[k] += hw[s] * xs[k];
        }
        if (a.reads > 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) o0[k] += f[0][s] * xs[k];
            if (a.reads > 1) {
#pragma unroll
                for (int k = 0; k < 8; ++k) o1[k] += f[1][s] * xs[k];
            }
        }
    }

    if (ext.h_base_out) {
        if (ext.h_base_bf16) {
            __stcs(reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(ext.h_base_out) + (size_t) r * W) + tid,
                   pack_bf16_8(hb));
        } else {
            float4* h4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(ext.h_base_out) + (size_t) r * W + base);
            h4[0] = make_float4(hb[0], hb[1], hb[2], hb[3]);
            h4[1] = make_float4(hb[4], hb[5], hb[6], hb[7]);
        }
    }
    if (a.reads == 0) {
        bk::pdl_launch_dependents();
        return;
    }

    float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        ss0 += o0[k] * o0[k];
        ss1 += o1[k] * o1[k];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, off);
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, off);
    }
    if (lane == 0) {
        part[0][warp] = ss0;
        part[1][warp] = ss1;
    }
    __syncthreads();
    float inv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 12; ++w) sum += part[j][w];
        inv[j] = rsqrtf(sum / (float) W + a.eps);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4* nrm4 = reinterpret_cast<const float4*>(rd.norm + base);
        const float4 nw0 = nrm4[0], nw1 = nrm4[1];
        const float* src_o = (j == 0) ? o0 : o1;
        float y[8] = {
            src_o[0] * inv[j] * nw0.x, src_o[1] * inv[j] * nw0.y, src_o[2] * inv[j] * nw0.z, src_o[3] * inv[j] * nw0.w,
            src_o[4] * inv[j] * nw1.x, src_o[5] * inv[j] * nw1.y, src_o[6] * inv[j] * nw1.z, src_o[7] * inv[j] * nw1.w,
        };
        emit_read_8(rd, r, tid, lane, rows, y);
        const bool do_ln = (j == a.reads - 1) && (ext.ln_mx_codes != nullptr) && (ext.ln_w != nullptr);
        if (do_ln) {
            float sum_y = y[0] + y[1] + y[2] + y[3] + y[4] + y[5] + y[6] + y[7];
            __syncthreads();
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_y += __shfl_xor_sync(0xffffffffu, sum_y, off);
            if (lane == 0) part[0][warp] = sum_y;
            __syncthreads();
            float mean = 0.f;
#pragma unroll
            for (int w = 0; w < 12; ++w) mean += part[0][w];
            mean /= (float) W;
            float vsq = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = y[k] - mean;
                vsq += d * d;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) vsq += __shfl_xor_sync(0xffffffffu, vsq, off);
            if (lane == 0) part[1][warp] = vsq;
            __syncthreads();
            float vsum = 0.f;
#pragma unroll
            for (int w = 0; w < 12; ++w) vsum += part[1][w];
            const float inv_std = rsqrtf(vsum / (float) W + ext.ln_eps);
            const float4* lw4 = reinterpret_cast<const float4*>(ext.ln_w + base);
            const float4* lb4 = ext.ln_b ? reinterpret_cast<const float4*>(ext.ln_b + base) : nullptr;
            const float4 lw0 = lw4[0], lw1 = lw4[1];
            const float4 lb0 = lb4 ? lb4[0] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 lb1 = lb4 ? lb4[1] : make_float4(0.f, 0.f, 0.f, 0.f);
            float z[8] = {
                (y[0] - mean) * inv_std * lw0.x + lb0.x, (y[1] - mean) * inv_std * lw0.y + lb0.y,
                (y[2] - mean) * inv_std * lw0.z + lb0.z, (y[3] - mean) * inv_std * lw0.w + lb0.w,
                (y[4] - mean) * inv_std * lw1.x + lb1.x, (y[5] - mean) * inv_std * lw1.y + lb1.y,
                (y[6] - mean) * inv_std * lw1.z + lb1.z, (y[7] - mean) * inv_std * lw1.w + lb1.w,
            };
            float amax = fmaxf(fmaxf(fmaxf(fabsf(z[0]), fabsf(z[1])), fmaxf(fabsf(z[2]), fabsf(z[3]))),
                               fmaxf(fmaxf(fabsf(z[4]), fabsf(z[5])), fmaxf(fabsf(z[6]), fabsf(z[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t sb = 0u;
            float scale_inv = 0.f;
            if (amax > 0.f) {
                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                int exp = (int) ((bits >> 23) & 0xffu);
                if (bits & 0x7fffffu) ++exp;
                if (exp < 0) exp = 0;
                if (exp > 254) exp = 254;
                sb = (uint8_t) exp;
                scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
            }
            uint32_t w0 = 0, w1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t c0 = (uint8_t) __nv_cvt_float_to_fp8(z[i] * scale_inv, __NV_SATFINITE, __NV_E4M3);
                const uint8_t c1 = (uint8_t) __nv_cvt_float_to_fp8(z[4 + i] * scale_inv, __NV_SATFINITE, __NV_E4M3);
                w0 |= ((uint32_t) c0) << (8 * i);
                w1 |= ((uint32_t) c1) << (8 * i);
            }
            __stcs(reinterpret_cast<uint2*>(ext.ln_mx_codes + (size_t) r * W) + tid, make_uint2(w0, w1));
            if ((lane & 3) == 0) ext.ln_mx_scales[sf_idx_128x4_st(r, g, W >> 5)] = sb;
        }
    }
    bk::pdl_launch_dependents();
}

}  // namespace

void embed_streams_i8(const uint16_t* table, const int32_t* tokens, int rows, int width, void* streams, void* stream) {
    if (rows <= 0) return;
    if (width != 3072) basalt::throw_runtime("mistral5 embed_streams_i8: width != 3072");
    embed_streams_i8_kernel<<<(unsigned) rows, 384, 0, (cudaStream_t) stream>>>(table, tokens,
                                                                                static_cast<RowI8*>(streams));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 embed_streams_i8: %s", cudaGetErrorString(e));
}

void stream_step_i8(void* streams, const void* update, bool update_bf16, const void* update2, const float* write,
                    const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                    int width, void* stream, const StreamStepExt* ext) {
    if (rows <= 0) return;
    if (width != 3072 || n_reads < 0 || n_reads > 2 || (write && (!update || !update_bf16)))
        basalt::throw_runtime("mistral5 stream_step_i8: invalid args");
    StepArgs a{static_cast<float*>(streams), static_cast<const float*>(update), static_cast<const float*>(update2),
               write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    StepVec2Ext vx{};
    if (ext) {
        vx.update_prev = static_cast<const uint16_t*>(ext->update_prev);
        vx.write_prev = ext->write_prev;
        vx.retain_prev = ext->retain_prev;
        vx.h_base_out = ext->h_base_out;
        vx.h_base_read = ext->h_base_read;
        vx.h_base_retain = ext->h_base_retain;
        vx.h_base_bf16 = ext->h_base_bf16;
        vx.skip_store = ext->skip_store;
        vx.ln_w = ext->ln_w;
        vx.ln_b = ext->ln_b;
        vx.ln_eps = ext->ln_eps;
        vx.ln_mx_codes = ext->ln_mx_codes;
        vx.ln_mx_scales = ext->ln_mx_scales;
    }
    bk::launch_pdl(step_rows_i8_g32_kernel, dim3((unsigned) rows), dim3(384), 0, (cudaStream_t) stream, a, rows, vx);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step_i8: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
