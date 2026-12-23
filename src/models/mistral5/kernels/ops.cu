// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include <cuda_pipeline.h>
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) embed_streams_bf16_kernel(const uint16_t* __restrict__ table,
                                                                       const int32_t* __restrict__ tokens, int width, int copies,
                                                                       uint16_t* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    uint16_t* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width)
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = b[u];
        }
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) replicate_bf16_kernel(const float* __restrict__ x, int width,
                                                                  uint16_t* __restrict__ out) {
    const int r = blockIdx.x;
    uint16_t* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const uint16_t v = __bfloat16_as_ushort(__float2bfloat16_rn(x[(size_t) r * width + i]));
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
    }
}

__global__ void bf16_lo_vec4_kernel(const float4* __restrict__ x, uint2* __restrict__ hl, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 xv = x[i];
        const uint2 hv = hl[i];
        const uint32_t h0 = hv.x & 0xFFFFu, h1 = hv.x >> 16, h2 = hv.y & 0xFFFFu, h3 = hv.y >> 16;
        const uint32_t l0 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.x - __uint_as_float(h0 << 16)));
        const uint32_t l1 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.y - __uint_as_float(h1 << 16)));
        const uint32_t l2 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.z - __uint_as_float(h2 << 16)));
        const uint32_t l3 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.w - __uint_as_float(h3 << 16)));
        hl[i] = make_uint2(l0 | (l1 << 16), l2 | (l3 << 16));
    }
}

constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

__global__ void __launch_bounds__(kThreads) latent_combine_bf16_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                        int k, int width, const float* __restrict__ norm,
                                                                        float eps, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float vals[4] = {};
    float ss = 0.f;
    int t = 0;
    for (int i = threadIdx.x; i < width; i += kThreads, ++t) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        vals[t] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    t = 0;
    for (int i = threadIdx.x; i < width; i += kThreads, ++t)
        o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(vals[t] * inv * norm[i]));
}

__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * norm[i];
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out,
                                float* __restrict__ in_copy) {
    bk::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
}

__device__ __forceinline__ float load_proj_elem(const float* p) { return *p; }
__device__ __forceinline__ float load_proj_elem(const uint16_t* p) { return __uint_as_float((uint32_t) (*p) << 16); }

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
template <typename ProjT>
__global__ void gdp_conv_commit_kernel(const ProjT* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const ProjT* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? load_proj_elem(src + (size_t) t * ld + c) : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}

// gdp_conv and gdp_prep of a window's rows in one launch: a block a 128-column vector of a row (its channels' convolution;
// a q or k vector then L2-normed by warp 0 in gdp_prep's lane order, so the bits are the two calls'), the row's last
// block its decay and betas.
// Row r of a window (proj, state, out, in_copy and ab its own; the raw decay inputs and betas at ab_in, prepared into
// ab): the block's vector `vec`.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    conv_prep_row(proj, ld, wt, state, cols, taps, out, in_copy, ab, ab, ld_ab, a_log, dt_bias, heads, n, blockIdx.y, blockIdx.x, v);
}

// gdp_conv_prep for a prompt chunk: a block a 128-column vector of kConvRows consecutive rows, the convolution's taps
// sliding in registers (a window's row loads taps - 1 inputs the row before loaded too), the same sums and norms as
// conv_prep_row's (the bits of gdp_conv_prep_kernel).
constexpr int kConvRows = 8;
constexpr int kConvRowsFrom = 64;    // rows from which gdp_conv_prep runs kConvRows rows a block
template <int TAPS, typename ProjT = float, typename OutT = float>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(const ProjT* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, const float* __restrict__ state,
                                                                   int cols, OutT* __restrict__ out, float* __restrict__ in_copy,
                                                                   float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows, int state_from_proj) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * kConvRows, r1 = min(r0 + kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = (tt >= 0 || state_from_proj) ? load_proj_elem(proj + (int64_t) tt * ld + c)
                                             : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = load_proj_elem(proj + (size_t) r * ld + c);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
        if (in_copy) in_copy[(size_t) r * cols + c] = xs[TAPS - 1];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        if constexpr (std::is_same_v<OutT, uint16_t>)
            out[(size_t) r * cols + c] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        else
            out[(size_t) r * cols + c] = y;
    }
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   const GdpSeg* __restrict__ segs, int nseg, GdpOff off) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    int k = 0;
    while (k + 1 < nseg && rg >= segs[k + 1].row0) ++k;
    const GdpSeg sg = segs[k];
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, sg.conv_state + off.conv_state, cols, taps, sg.rec_conv + off.rec,
                  sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  rg - sg.row0, blockIdx.x, v);
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                                          float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    // State comes from the previous token step (independent of gdp_conv_prep); stream it before pdl_wait().
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = __ldcs(&srow[lane + 32 * i]);
    bk::pdl_wait();
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) __stcs(&orow[lane + 32 * i], s[i]);
}

template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                   float* __restrict__ out) {
    scan_rows<N>(conv, ab, ld_ab, state, state_out, rows, heads, out);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N, typename ConvT = float>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const ConvT* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const ConvT* cr = conv + (size_t) r * (qc + heads * N * kGdpK + heads * N * kGdpV);
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = load_proj_elem(cr + (size_t) h * kGdpK + lane + 32 * i);
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = load_proj_elem(cr + qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i);
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 4 warps: 16 value rows of one head. A fifth warp feeds them: a lane copies each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
constexpr int kScanStages = 8;
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanBlkWarps = 4;
constexpr int kScanRowsWarp = 4;
constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;   // value rows of a block

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                                   float* __restrict__ out) {
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {   // the producer: one lane
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            float* dst = stage + (size_t) sl * RS;
            const float* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, RS * 4);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 4, full + sl);
            bulk_copy(dst + kGdpK, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 4, full + sl);
            bulk_copy(dst + REC, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + VOFF + j * kScanBlkRows, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0, kScanBlkRows * 4, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const float* row = stage + (size_t) sl * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * kScanBlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_bf16_kernel(
    const uint16_t* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab, const float* __restrict__ state,
    float* __restrict__ state_out, int rows, int heads, float* __restrict__ out) {
    // Packed 16B-aligned stage row in bytes: q[128 bf16] + k[N*128 bf16] + rec[16 fp32] + v[N*16 bf16]
    constexpr int kQKBytes = kGdpK * (1 + N) * 2;
    constexpr int kRecOff = kQKBytes;
    constexpr int kVOff = kRecOff + kScanRec * 4;
    constexpr int kRowBytes = kVOff + N * kScanBlkRows * 2;
    static_assert(kRowBytes % 16 == 0, "bf16 scan stage row 16B aligned");
    extern __shared__ __align__(16) uint8_t stage_u8[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage_u8 + (size_t) kScanStages * kRowBytes);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            uint8_t* dst = stage_u8 + (size_t) sl * kRowBytes;
            const uint16_t* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, kRowBytes);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 2, full + sl);
            bulk_copy(dst + kGdpK * 2, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 2, full + sl);
            bulk_copy(dst + kRecOff, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + kVOff + j * kScanBlkRows * 2, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0,
                          kScanBlkRows * 2, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    auto load_bf16x4 = [](const uint16_t* p) -> float4 {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
    };
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const uint8_t* row_b = stage_u8 + (size_t) sl * kRowBytes;
        const uint16_t* qk = reinterpret_cast<const uint16_t*>(row_b);
        const float* rec_p = reinterpret_cast<const float*>(row_b + kRecOff);
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(row_b + kVOff);
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
            const uint16_t* kp = qk + kGdpK * (j == N ? 0 : 1 + j);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = load_bf16x4(kp + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(rec_p + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (load_proj_elem(vp + j * kScanBlkRows + vl) - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = load_bf16x4(qk + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     Q81* __restrict__ yq) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float* yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        yr[lane + 32 * i] = v;
        if (yq) q8_1_put(v, yq, ((int64_t) r * heads + h) * kGdpV + lane + 32 * i);
    }
}

__device__ __forceinline__ size_t sf_idx_128x4_ops(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

template <typename ProjT = float, bool kSwizzleLt = false>
__global__ void gdp_gate_norm_mxfp8_kernel(const float* __restrict__ x, const ProjT* __restrict__ gate, int64_t ld,
                                           const float* __restrict__ w, float eps, int heads,
                                           uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, int row_off) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const ProjT* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = load_proj_elem(gr + lane + 32 * i);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    uint8_t* cr = codes + ((size_t) r * heads + h) * kGdpV;
    const int kb_total = heads * (kGdpV >> 5);
    uint8_t* sr = scales + ((size_t) r * heads + h) * (kGdpV >> 5);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        float amax = fabsf(v);
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
            if (e < -127) e = -127;
            if (e > 127) e = 127;
            sb = (uint8_t) (e + 127);
            inv_s = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
        }
        cr[lane + 32 * i] = (uint8_t) __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) {
            if constexpr (kSwizzleLt)
                scales[sf_idx_128x4_ops(row_off + r, h * (kGdpV >> 5) + i, kb_total)] = sb;
            else
                sr[i] = sb;
        }
    }
}

template <typename ProjT = float>
__global__ void gdp_gate_norm_nvfp4_kernel(const float* __restrict__ x, const ProjT* __restrict__ gate, int64_t ld,
                                           const float* __restrict__ w, float eps, int heads,
                                           uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const ProjT* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = load_proj_elem(gr + lane + 32 * i);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    const int sub = lane >> 4, tl = lane & 15;
    uint8_t* cr = codes + ((size_t) r * heads + h) * (kGdpV >> 1);
    uint8_t* sr = scales + ((size_t) r * heads + h) * (kGdpV >> 4);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        float amax = fabsf(v);
#pragma unroll
        for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax * (8.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            const float s_real = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
            inv_s = s_real > 0.0f ? (8.0f / s_real) : 0.0f;
        }
        const float v_odd = __shfl_xor_sync(0xffffffffu, v, 1);
        if ((tl & 1) == 0) {
#if __CUDA_ARCH__ >= 1200
            uint32_t out = 0;
            asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }"
                         : "=r"(out) : "f"(v_odd * inv_s), "f"(v * inv_s));
            cr[i * 16 + sub * 8 + (tl >> 1)] = (uint8_t) out;
#else
            cr[i * 16 + sub * 8 + (tl >> 1)] = 0;
#endif
        }
        if (tl == 0) sr[i * 2 + sub] = sb;
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_streams_bf16(const uint16_t* table, const int32_t* tokens, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams_bf16");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

void replicate_streams_bf16(const float* x, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    replicate_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams_bf16");
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(relu2_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, x, y, n, cap);
    check("relu2");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine: more than 16 slots a row");
    bk::launch_pdl(latent_combine_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
        eps, out);
    check("latent_combine");
}

void latent_combine_bf16(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps,
                         uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads)
        throw std::runtime_error("mistral5 latent_combine_bf16: k or width out of range");
    bk::launch_pdl(latent_combine_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width,
                   norm, eps, out_bf16);
    check("latent_combine_bf16");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(hi_lo) & 7u) == 0) {
        const int64_t n4 = n >> 2;
        bf16_lo_vec4_kernel<<<elems_grid(n4), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(hi_lo), n4);
    } else {
        bf16_lo_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, hi_lo, n);
    }
    check("bf16_lo");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, a, b, y, n);
    check("add");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<float><<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_commit_bf16(const uint16_t* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                          void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<uint16_t><<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit_bf16");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    if (rows >= kConvRowsFrom) {   // a prompt chunk's rows: a block a vector of kConvRows rows, the same bits
        const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
        const auto go = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab,
                           a_log, dt_bias, s.heads, s.n, rows, 0);
        };
        switch (s.conv) {
        case 2: go(gdp_conv_prep_rows_kernel<2, float, float>); break;
        case 3: go(gdp_conv_prep_rows_kernel<3, float, float>); break;
        case 4: go(gdp_conv_prep_rows_kernel<4, float, float>); break;
        case 5: go(gdp_conv_prep_rows_kernel<5, float, float>); break;
        case 6: go(gdp_conv_prep_rows_kernel<6, float, float>); break;
        case 7: go(gdp_conv_prep_rows_kernel<7, float, float>); break;
        case 8: go(gdp_conv_prep_rows_kernel<8, float, float>); break;
        default: go(gdp_conv_prep_rows_kernel<9, float, float>); break;
        }
    } else {
        bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (cudaStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                       s.heads, s.n);
    }
    check("gdp_conv_prep");
}

void gdp_conv_prep_bf16(const uint16_t* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                        float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                        void* stream, bool state_from_proj) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep_bf16: 2 to 9 taps");
    const int cols = s.conv_cols();
    const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab, a_log,
                       dt_bias, s.heads, s.n, rows, state_from_proj ? 1 : 0);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2, uint16_t, float>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3, uint16_t, float>); break;
    case 4: go(gdp_conv_prep_rows_kernel<4, uint16_t, float>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5, uint16_t, float>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6, uint16_t, float>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7, uint16_t, float>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8, uint16_t, float>); break;
    default: go(gdp_conv_prep_rows_kernel<9, uint16_t, float>); break;
    }
    check("gdp_conv_prep_bf16");
}

void gdp_conv_prep_bf16_out(const uint16_t* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                            uint16_t* out, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                            void* stream, bool state_from_proj) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep_bf16_out: 2 to 9 taps");
    const int cols = s.conv_cols();
    const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, (float*) nullptr,
                       ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows, state_from_proj ? 1 : 0);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2, uint16_t, uint16_t>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3, uint16_t, uint16_t>); break;
    case 4: go(gdp_conv_prep_rows_kernel<4, uint16_t, uint16_t>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5, uint16_t, uint16_t>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6, uint16_t, uint16_t>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7, uint16_t, uint16_t>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8, uint16_t, uint16_t>); break;
    default: go(gdp_conv_prep_rows_kernel<9, uint16_t, uint16_t>); break;
    }
    check("gdp_conv_prep_bf16_out");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps), (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (cudaStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3:
        bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_gram(const float* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_gram_bf16(const uint16_t* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram_bf16: 1 to 4 Householder steps");
    }
    check("gdp_gram_bf16");
}

void gdp_scan_prompt(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) (s.heads * (kGdpV / kScanBlkRows)));
    const cudaStream_t st = (cudaStream_t) stream;
    const auto go = [&](auto kernel, int n) {
        const size_t smem = (size_t) kScanStages * (kGdpK * (1 + n) + kScanRec + n * kScanBlkRows) * sizeof(float) + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((kScanBlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: go(gdp_scan_prompt_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_kernel<4>, 4); break;
    default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt");
}

void gdp_scan_prompt_bf16(const uint16_t* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                          const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) (s.heads * (kGdpV / kScanBlkRows)));
    const cudaStream_t st = (cudaStream_t) stream;
    const auto go = [&](auto kernel, int n) {
        const size_t row_b = (size_t) kGdpK * (1 + n) * 2 + kScanRec * 4 + (size_t) n * kScanBlkRows * 2;
        const size_t smem = (size_t) kScanStages * row_b + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((kScanBlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: go(gdp_scan_prompt_bf16_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_bf16_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_bf16_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_bf16_kernel<4>, 4); break;
    default: throw std::runtime_error("mistral5 gdp_scan_prompt_bf16: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt_bf16");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, static_cast<Q81*>(yq));
    check("gdp_gate_norm");
}

void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                         uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<float, false>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, 0);
    check("gdp_gate_norm_mxfp8");
}

void gdp_gate_norm_mxfp8_bf16(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                              uint8_t* codes, uint8_t* scales, void* stream, bool swizzle_128x4, int row_off) {
    if (rows <= 0) return;
    if (swizzle_128x4)
        bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<uint16_t, true>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                       (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, row_off);
    else
        bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<uint16_t, false>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                       (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, 0);
    check("gdp_gate_norm_mxfp8_bf16");
}

void gdp_gate_norm_nvfp4(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                         uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_nvfp4_kernel<float>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales);
    check("gdp_gate_norm_nvfp4");
}

void gdp_gate_norm_nvfp4_bf16(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                              uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_nvfp4_kernel<uint16_t>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales);
    check("gdp_gate_norm_nvfp4_bf16");
}

namespace {

__device__ __forceinline__ float decode_mx8_elem(const uint8_t* blk, int idx_in_128) {
    const uint32_t u = blk[idx_in_128 >> 5];
    const float scale = u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
    __nv_fp8_e4m3 c;
    c.__x = blk[4 + idx_in_128];
    const float v = (float) c * scale;
    return isfinite(v) ? v : 0.0f;
}

template <bool kMseClip>
__global__ void mx8_to_q4_0_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ q, int64_t blocks, int kb) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = b / kb;
    const int j = (int) (b % kb);
    const uint8_t* blk = w + (row * (kb >> 2) + (j >> 2)) * 132;
    const float v = decode_mx8_elem(blk, (j & 3) * 32 + lane);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float d = 0.0f;
    if constexpr (kMseClip) {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, fabsf(v) == amax);
        const float signed_max = __shfl_sync(0xFFFFFFFFu, v, __ffs(m) - 1);
        const float base_d = signed_max / -8.0f;
        const float shrinks[7] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_err = 1e38f;
#pragma unroll
        for (int si = 0; si < 7; ++si) {
            const float cand_d = __half2float(__float2half(base_d * shrinks[si]));
            const float id = cand_d != 0.0f ? 1.0f / cand_d : 0.0f;
            const int qi = max(0, min(15, (int) floorf(v * id + 8.5f)));
            const float diff = v - (float) (qi - 8) * cand_d;
            float err = diff * diff;
            for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, o);
            if (err < best_err) { best_err = err; d = cand_d; }
        }
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int x0 = max(0, min(15, (int) floorf(v * id + 8.5f)));
        const int x1 = __shfl_sync(0xFFFFFFFFu, x0, (lane + 16) & 31);
        uint8_t* out = q + b * 18;
        if (lane < 16) out[2 + lane] = (uint8_t) (x0 | (x1 << 4));
        if (lane == 0) *reinterpret_cast<__half*>(out) = __float2half(d);
    } else {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, fabsf(v) == amax);
        const float signed_max = __shfl_sync(0xFFFFFFFFu, v, __ffs(m) - 1);
        d = signed_max / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float hi = __shfl_sync(0xFFFFFFFFu, v, (lane + 16) & 31);
        uint8_t* out = q + b * 18;
        if (lane < 16) {
            const int x0 = min(15, (int) (v * id + 8.5f));
            const int x1 = min(15, (int) (hi * id + 8.5f));
            out[2 + lane] = (uint8_t) (x0 | (x1 << 4));
        }
        if (lane == 0) *reinterpret_cast<__half*>(out) = __float2half(d);
    }
}

// One block (8 warps = 256 threads) per 256-value Q4_K super-block (144 bytes): 8 sub-blocks of 32 values.
template <bool kMseClip>
__global__ void mx8_to_q4_k_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ q, int64_t sblocks, int ksb) {
    const int64_t sb = (int64_t) blockIdx.x;
    if (sb >= sblocks) return;
    const int sub = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int64_t row = sb / ksb;
    const int sbi = (int) (sb % ksb);
    const uint8_t* blk = w + (row * (int64_t) (ksb * 2) + sbi * 2 + (sub >> 2)) * 132;
    const float v = decode_mx8_elem(blk, (sub & 3) * 32 + lane);

    float vmin = v, vmax = v;
    for (int o = 16; o > 0; o >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, o));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, o));
    }
    const float wmin = fminf(vmin, 0.0f), wmax = fmaxf(vmax, 0.0f);
    float sub_d = (wmax - wmin) / 15.0f;
    float sub_m = -wmin;
    if constexpr (kMseClip) {
        const float shrinks[7] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_err = 1e38f;
#pragma unroll
        for (int si = 0; si < 7; ++si) {
            const float lo = wmin * shrinks[si], hi = wmax * shrinks[si];
            const float cd = (hi - lo) / 15.0f;
            const float cm = -lo;
            const float id = cd > 0.0f ? 1.0f / cd : 0.0f;
            const int qi = max(0, min(15, (int) rintf((v + cm) * id)));
            const float diff = v - ((float) qi * cd - cm);
            float err = diff * diff;
            for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, o);
            if (err < best_err) { best_err = err; sub_d = cd; sub_m = cm; }
        }
    }
    __shared__ float sd[8], sm[8];
    __shared__ uint8_t qsc[8], qmn[8];
    __shared__ uint8_t qvals[8][32];
    if (lane == 0) { sd[sub] = sub_d; sm[sub] = sub_m; }
    __syncthreads();

    __shared__ float dall_s, dmin_s;
    if (threadIdx.x == 0) {
        float max_d = 0.0f, max_m = 0.0f;
        for (int i = 0; i < 8; ++i) { max_d = fmaxf(max_d, sd[i]); max_m = fmaxf(max_m, sm[i]); }
        const __half hd = __float2half(max_d / 63.0f);
        const __half hm = __float2half(max_m / 63.0f);
        dall_s = __half2float(hd);
        dmin_s = __half2float(hm);
        uint8_t* out = q + sb * 144;
        *reinterpret_cast<__half2*>(out) = make_half2(hd, hm);
        const float id = dall_s > 0.0f ? 1.0f / dall_s : 0.0f;
        const float im = dmin_s > 0.0f ? 1.0f / dmin_s : 0.0f;
        for (int i = 0; i < 8; ++i) {
            qsc[i] = (uint8_t) min(63, max(0, (int) rintf(sd[i] * id)));
            qmn[i] = (uint8_t) min(63, max(0, (int) rintf(sm[i] * im)));
        }
        uint8_t* sc = out + 4;
        for (int i = 0; i < 4; ++i) {
            sc[i]     = (uint8_t) ((qsc[i] & 63) | ((qsc[i + 4] >> 4) << 6));
            sc[i + 4] = (uint8_t) ((qmn[i] & 63) | ((qmn[i + 4] >> 4) << 6));
            sc[i + 8] = (uint8_t) ((qsc[i + 4] & 0xF) | ((qmn[i + 4] & 0xF) << 4));
        }
    }
    __syncthreads();

    const float eff_d = dall_s * (float) qsc[sub];
    const float eff_m = dmin_s * (float) qmn[sub];
    const float inv_d = eff_d > 0.0f ? 1.0f / eff_d : 0.0f;
    qvals[sub][lane] = (uint8_t) max(0, min(15, (int) rintf((v + eff_m) * inv_d)));
    __syncthreads();

    if (threadIdx.x < 128) {
        const int il = threadIdx.x >> 5;   // 0..3
        const int l = threadIdx.x & 31;    // 0..31
        uint8_t* qs = q + sb * 144 + 16;
        qs[32 * il + l] = (uint8_t) (qvals[2 * il][l] | (qvals[2 * il + 1][l] << 4));
    }
}

__global__ void bf16_to_mx8_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t blocks128, int k128) {
    const int lane = threadIdx.x & 31;
    const int sub = (threadIdx.x >> 5) & 3;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 7) + (threadIdx.x >> 7);
    if (b >= blocks128) return;
    const int64_t row = b / k128;
    const int g = (int) (b % k128);
    const uint16_t h = src[(row * (int64_t) k128 + g) * 128 + sub * 32 + lane];
    float v = __uint_as_float((uint32_t) h << 16);
    if (!isfinite(v)) v = 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    uint8_t ue8m0 = 0;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const int e = (int) ceilf(log2f(amax / 448.0f));
        const int clamped = max(-126, min(127, e));
        ue8m0 = (uint8_t) (clamped + 127);
        inv = __uint_as_float((uint32_t) (127 - clamped) << 23);
    }
    uint8_t* out = dst + b * 132;
    if (lane == 0) out[sub] = ue8m0;
    out[4 + sub * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
}

}  // namespace

__device__ __forceinline__ uint8_t cvt_f32x2_e2m1_ops(float lo, float hi) {
#if __CUDA_ARCH__ >= 1200
    uint32_t out = 0;
    asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }"
                 : "=r"(out) : "f"(hi), "f"(lo));
    return (uint8_t) out;
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = x < 0.0f ? 8u : 0u;
        float a = fabsf(x);
        uint8_t c = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u :
                    a < 2.5f  ? 4u : a < 3.5f  ? 5u : a < 5.0f  ? 6u : 7u;
        return s | c;
    };
    return (uint8_t) (q1(lo) | (q1(hi) << 4));
#endif
}

__device__ __forceinline__ float e2m1_deq(uint8_t nib) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

void mx8_to_q4_0(const uint8_t* w, void* q4_0, int64_t rows, int64_t K, bool mse_clip, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 mx8_to_q4_0: K must be a multiple of 128");
    const int64_t blocks = rows * (K / 32);
    if (mse_clip)
        mx8_to_q4_0_kernel<true><<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_0), blocks, (int) (K / 32));
    else
        mx8_to_q4_0_kernel<false><<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_0), blocks, (int) (K / 32));
    check("mx8_to_q4_0");
}

// 16 half-warps/block, one half-warp (16 lanes) per 16-value NVFP4 block (8 contiguous E2M1 bytes + 1 UE4M3 scale boosted 64x).
template <bool kMseClip, bool kSwizzleLt = false>
__global__ void mx8_to_nvfp4_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                    int64_t blocks, int kb16) {
    constexpr float kBoost = 64.0f;
    const int64_t b = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    if (b >= blocks) return;
    const int t = threadIdx.x & 15;
    const int64_t row = b / kb16;
    const int bi = (int) (b % kb16);
    const uint8_t* blk = w + (row * (int64_t) (kb16 >> 3) + (bi >> 3)) * 132;
    const float v = decode_mx8_elem(blk, (bi & 7) * 16 + t);
    const float vb = v * kBoost;

    float amax = fabsf(vb);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));

    uint8_t best_sb = 0u;
    float best_inv = 0.0f;
    if (amax > 0.0f) {
        const float s0 = amax * (1.0f / 6.0f);
        if constexpr (kMseClip) {
            constexpr float kShrinks[7] = {1.0f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f};
            float best_err = 1e38f;
#pragma unroll
            for (int si = 0; si < 7; ++si) {
                const uint8_t sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(s0 * kShrinks[si], 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
                const float sr = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
                const float inv = sr > 0.0f ? (1.0f / sr) : 0.0f;
                const uint8_t qn = cvt_f32x2_e2m1_ops(vb * inv, 0.0f) & 15u;
                const float d = vb - e2m1_deq(qn) * sr;
                float err = d * d;
#pragma unroll
                for (int m = 8; m >= 1; m >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, m);
                if (err < best_err) { best_err = err; best_sb = sb; best_inv = inv; }
            }
        } else {
            best_sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(s0, 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            const float sr = __half2float(__nv_cvt_fp8_to_halfraw(best_sb, __NV_E4M3));
            best_inv = sr > 0.0f ? (1.0f / sr) : 0.0f;
        }
    }
    const float vb_odd = __shfl_xor_sync(0xFFFFFFFFu, vb, 1);
    if ((t & 1) == 0) codes[b * 8 + (t >> 1)] = cvt_f32x2_e2m1_ops(vb * best_inv, vb_odd * best_inv);
    if (t == 0) {
        if constexpr (kSwizzleLt)
            scales[sf_idx_128x4_ops((int) row, bi, kb16)] = best_sb;
        else
            scales[b] = best_sb;
    }
}

__global__ void mx8_to_lt_mx8_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                     int64_t blocks128, int kb128) {
    // 256 threads = 2 superblocks of 128 elements (1 thread per E4M3 byte).
    const int64_t b = (int64_t) blockIdx.x * 2 + (threadIdx.x >> 7);
    if (b >= blocks128) return;
    const int t = threadIdx.x & 127;
    const int64_t row = b / kb128;
    const int bi = (int) (b % kb128);
    const uint8_t* blk = w + b * 132;
    codes[b * 128 + t] = blk[4 + t];
    if (t < 4) {
        const uint8_t s = blk[t];
        scales[sf_idx_128x4_ops((int) row, bi * 4 + t, kb128 * 4)] = (s == 0xFFu) ? 0u : s;
    }
}

__global__ void quantize_f32_to_mxfp8_lt_kernel(const float* __restrict__ x, int rows, int K,
                                                uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int kb = K >> 5;
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= (int64_t) rows * kb) return;
    const int lane = threadIdx.x & 31;
    const int r = (int) (b / kb);
    const int j = (int) (b % kb);
    const float v = x[b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    codes[b * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) scales[sf_idx_128x4_ops(r, j, kb)] = sb;
}

__global__ void relu2_bf16_to_mxfp8_lt_kernel(const uint16_t* __restrict__ x, int rows, int K, float cap, float inv_cap,
                                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    // 16 lanes per 32-element MXFP8 block (each lane processes 2 adjacent BF16 elements via uint32_t load / uint16_t store).
    const int kb = K >> 5;
    const int64_t b = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    if (b >= (int64_t) rows * kb) return;
    const int t = threadIdx.x & 15;
    const int r = (int) (b / kb);
    const int j = (int) (b % kb);
    const uint32_t u = reinterpret_cast<const uint32_t*>(x)[b * 16 + t];
    const float x0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float x1 = __uint_as_float(u & 0xFFFF0000u);
    auto r2 = [&](float v) -> float {
        if (v <= 0.0f) return 0.0f;
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(v * inv_cap));
        const float c = cap * t;
        return c * c;
    };
    const float y0 = r2(x0), y1 = r2(x1);
    float amax = fmaxf(y0, y1);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    const uint16_t c0 = (uint16_t) (uint8_t) __nv_cvt_float_to_fp8(y0 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint16_t c1 = (uint16_t) (uint8_t) __nv_cvt_float_to_fp8(y1 * inv, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<uint16_t*>(codes)[b * 16 + t] = (uint16_t) (c0 | (c1 << 8));
    if (t == 0) scales[sf_idx_128x4_ops(r, j, kb)] = sb;
}

void mx8_to_nvfp4(const uint8_t* w, void* nv4, int64_t rows, int64_t K, bool mse_clip, void* stream, bool swizzle_128x4) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 mx8_to_nvfp4: K must be a multiple of 128");
    const int kb16 = (int) (K / 16);
    const int64_t blocks = rows * kb16;
    const size_t sc_off = ((size_t) rows * (size_t) (K >> 1) + 15) & ~(size_t) 15;
    auto* codes = static_cast<uint8_t*>(nv4);
    uint8_t* scales = codes + sc_off;
    const unsigned grid = (unsigned) ((blocks + 15) / 16);
    if (swizzle_128x4) {
        if (mse_clip) mx8_to_nvfp4_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
        else mx8_to_nvfp4_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
    } else {
        if (mse_clip) mx8_to_nvfp4_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
        else mx8_to_nvfp4_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
    }
    check("mx8_to_nvfp4");
}

void mx8_to_lt_mx8(const uint8_t* w, void* out, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0 || rows % 128 != 0 || K % 128 != 0)
        throw std::invalid_argument("mistral5 mx8_to_lt_mx8: rows and K must be multiples of 128");
    const int kb128 = (int) (K / 128);
    const int64_t blocks128 = rows * kb128;
    const size_t sc_off = ((size_t) rows * (size_t) K + 15) & ~(size_t) 15;
    auto* codes = static_cast<uint8_t*>(out);
    uint8_t* scales = codes + sc_off;
    mx8_to_lt_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks128, kb128);
    check("mx8_to_lt_mx8");
}

void quantize_f32_to_mxfp8_lt(const float* x, int rows, int K, uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) return;
    const int64_t blocks = (int64_t) rows * (K >> 5);
    quantize_f32_to_mxfp8_lt_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, rows, K, codes, scales);
    check("quantize_f32_to_mxfp8_lt");
}

void relu2_bf16_to_mxfp8_lt(const uint16_t* x, int rows, int K, float cap, uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) return;
    const int64_t blocks = (int64_t) rows * (K >> 5);
    relu2_bf16_to_mxfp8_lt_kernel<<<(unsigned) ((blocks + 15) / 16), 256, 0, (cudaStream_t) stream>>>(
        x, rows, K, cap, 1.0f / cap, codes, scales);
    check("relu2_bf16_to_mxfp8_lt");
}

void mx8_to_q4_k(const uint8_t* w, void* q4_k, int64_t rows, int64_t K, bool mse_clip, void* stream) {
    if (rows <= 0 || K <= 0 || K % 256 != 0) throw std::invalid_argument("mistral5 mx8_to_q4_k: K must be a multiple of 256");
    const int64_t sblocks = rows * (K / 256);
    if (mse_clip)
        mx8_to_q4_k_kernel<true><<<(unsigned) sblocks, 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_k), sblocks, (int) (K / 256));
    else
        mx8_to_q4_k_kernel<false><<<(unsigned) sblocks, 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_k), sblocks, (int) (K / 256));
    check("mx8_to_q4_k");
}

void bf16_to_mx8(const uint16_t* w, uint8_t* mx8, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 bf16_to_mx8: K must be a multiple of 128");
    const int64_t blocks128 = rows * (K / 128);
    bf16_to_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(w, mx8, blocks128, (int) (K / 128));
    check("bf16_to_mx8");
}

}  // namespace basalt::models::mistral5
