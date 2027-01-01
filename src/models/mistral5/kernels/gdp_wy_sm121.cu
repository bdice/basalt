// src/models/mistral5/kernels/gdp_wy_sm121.cu - Fused conv+WY-factored FP16 Tensor-Core GDP prefill for SM121.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float warp_sum(float x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
inline void check(const char* name) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", name, cudaGetErrorString(e));
}

__global__ void gdp_conv_commit_bf16_t4_kernel(const uint16_t* __restrict__ in, int64_t ld, float* __restrict__ state,
                                               int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    if (rows >= 3) {
        state[c] = __bfloat162float(__ushort_as_bfloat16(in[(size_t) (rows - 3) * ld + c]));
        state[(size_t) cols + c] = __bfloat162float(__ushort_as_bfloat16(in[(size_t) (rows - 2) * ld + c]));
        state[(size_t) 2 * cols + c] = __bfloat162float(__ushort_as_bfloat16(in[(size_t) (rows - 1) * ld + c]));
    } else if (rows == 2) {
        state[c] = state[(size_t) 2 * cols + c];
        state[(size_t) cols + c] = __bfloat162float(__ushort_as_bfloat16(in[c]));
        state[(size_t) 2 * cols + c] = __bfloat162float(__ushort_as_bfloat16(in[(size_t) ld + c]));
    } else if (rows == 1) {
        state[c] = state[(size_t) cols + c];
        state[(size_t) cols + c] = state[(size_t) 2 * cols + c];
        state[(size_t) 2 * cols + c] = __bfloat162float(__ushort_as_bfloat16(in[c]));
    }
}

// ---- WY-factored chunkwise Tensor-Core GDP prefill (N=3, conv=4, K=128, V=64) ----------------------------------------

constexpr int kWyChunkB = 16;
constexpr int kWyChunkM = kWyChunkB * 3;   // 48 Householder updates per chunk
constexpr int kWyScFloats = 84;            // 16 exp(G) + 16 exp(G_end-G) + 48 beta*exp(G) + 1 exp(G_end) + 3 pad

__device__ __forceinline__ void gdp_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void gdp_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void gdp_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdp_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ float4 bf16u2_to_f4(uint2 u) {
    return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

__device__ __forceinline__ void gdp_tri_inv_48(__half (*s_L16)[56], __half (*s_T16)[56], __half (*s_M16)[56],
                                               int warp, int lane, int group, int tig) {
    if (warp < 3 && lane < 16) {
        const int off = warp * 16;
        float m[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) m[k] = (k == lane) ? 1.0f : 0.0f;
#pragma unroll
        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) sum = fmaf(__half2float(s_L16[off + r][off + j]), m[j], sum);
            if (lane < r) m[r] = -sum;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const __half hv = __float2half(m[r]);
            s_M16[off + r][off + lane] = hv;
            s_T16[off + lane][off + r] = hv;
        }
    } else if (warp == 3) {
        for (int i = lane; i < 256; i += 32) {
            const int r = i >> 4, col = i & 15;
            s_M16[r][16 + col] = __float2half(0.0f);
            s_M16[r][32 + col] = __float2half(0.0f);
            s_M16[16 + r][32 + col] = __float2half(0.0f);
        }
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1, nj = warp & 1;
        const int a_r = (blk == 0) ? 16 : 32, a_c = (blk == 1) ? 16 : 0;
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group][a_c]);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group + 8][a_c]);
        const uint32_t* bc = reinterpret_cast<const uint32_t*>(&s_T16[a_c + nj * 8 + group][a_c]);
        float acc[4] = {};
        const uint32_t af[4] = {ar0[tig], ar1[tig], ar0[4 + tig], ar1[4 + tig]};
        gdp_mma_f16(acc, af, bc[tig], bc[4 + tig]);
        const int col = a_c + nj * 8 + tig * 2;
        if (blk == 2) {
            *reinterpret_cast<__half2*>(&s_M16[a_r + group][col]) = __floats2half2_rn(acc[0], acc[1]);
            *reinterpret_cast<__half2*>(&s_M16[a_r + group + 8][col]) = __floats2half2_rn(acc[2], acc[3]);
        } else {
            s_T16[col + 0][a_r + group] = __float2half(acc[0]);
            s_T16[col + 1][a_r + group] = __float2half(acc[1]);
            s_T16[col + 0][a_r + group + 8] = __float2half(acc[2]);
            s_T16[col + 1][a_r + group + 8] = __float2half(acc[3]);
        }
    }
    __syncthreads();
    if (warp < 4) {
        const int blk = warp >> 1, nj = warp & 1;
        const int r_off = blk ? 32 : 16, c_off = blk ? 16 : 0;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group][r_off]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group + 8][r_off]);
        const uint32_t* tc = reinterpret_cast<const uint32_t*>(&s_T16[c_off + nj * 8 + group][r_off]);
        float acc[4] = {};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16(acc, af, tc[tig], tc[4 + tig]);
        const int col = c_off + nj * 8 + tig * 2;
        *reinterpret_cast<__half2*>(&s_M16[r_off + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[r_off + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
        if (blk == 0) {
            s_T16[32 + col + 0][group] = __float2half(-acc[0]);
            s_T16[32 + col + 1][group] = __float2half(-acc[1]);
            s_T16[32 + col + 0][group + 8] = __float2half(-acc[2]);
            s_T16[32 + col + 1][group + 8] = __float2half(-acc[3]);
        }
    }
    __syncthreads();
    if (warp < 2) {
        const int nj = warp, col = nj * 8 + tig * 2;
        const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group][col]));
        const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group + 8][col]));
        float acc[4] = {t0.x, t0.y, t1.x, t1.y};
        const uint32_t* lr0 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group][16]);
        const uint32_t* lr1 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group + 8][16]);
        const uint32_t* mc = reinterpret_cast<const uint32_t*>(&s_T16[32 + nj * 8 + group][0]);
        const uint32_t af[4] = {lr0[tig], lr1[tig], lr0[4 + tig], lr1[4 + tig]};
        gdp_mma_f16(acc, af, mc[tig], mc[4 + tig]);
        s_T16[col + 0][32 + group] = __float2half(acc[0]);
        s_T16[col + 1][32 + group] = __float2half(acc[1]);
        s_T16[col + 0][32 + group + 8] = __float2half(acc[2]);
        s_T16[col + 1][32 + group + 8] = __float2half(acc[3]);
    }
    __syncthreads();
    if (warp < 2) {
        const int nj = warp, col = nj * 8 + tig * 2;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group][32]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group + 8][32]);
        const uint32_t* sc = reinterpret_cast<const uint32_t*>(&s_T16[nj * 8 + group][32]);
        float acc[4] = {};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16(acc, af, sc[tig], sc[4 + tig]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
    }
    __syncthreads();
}

struct alignas(16) GdpWyPrepSmem {
    __half s_k[kWyChunkM][136];
    __half s_v[kWyChunkM][72];
    __half s_M16[kWyChunkM][56];
    float s_G[kWyChunkB];
    float s_beta[kWyChunkM];
    union {
        struct {
            __half s_q[kWyChunkB][136];
            uint16_t raw[kWyChunkB + 3][384];
        } p1;
        struct {
            __half s_q[kWyChunkB][136];
            __half s_L16[kWyChunkM][56];
            __half s_T16[kWyChunkM][56];
            __half s_P[kWyChunkB][56];
            float s_decay[kWyChunkB][kWyChunkB];
        } p2;
    } u;
};
static_assert(sizeof(GdpWyPrepSmem) <= 49152, "GdpWyPrepSmem fits 2 CTAs/SM");

__global__ void __launch_bounds__(256, 2) gdp_wy_prep_kernel(
    const uint16_t* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, const float* __restrict__ ab, int64_t ld_ab,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    __half* __restrict__ K_out, __half* __restrict__ V_out, __half* __restrict__ M16_out,
    __half* __restrict__ Q_out, __half* __restrict__ P_out, float* __restrict__ SC_out,
    int rows, int n_chunks, int heads, int state_from_proj) {
    bk::pdl_wait();
    constexpr int kWarps = 8;
    const int chunk = blockIdx.x, head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int t0 = chunk * kWyChunkB;
    const int B = min(kWyChunkB, rows - t0);
    const int M = B * 3;
    const size_t hc = (size_t) head * n_chunks + chunk;

    __shared__ GdpWyPrepSmem sm;
    const int qc = heads * kGdpK, kc = heads * 3 * kGdpK, cols = qc + kc + heads * 3 * kGdpV;
    const int q_off = head * kGdpK;
    const int k_off = qc + head * (3 * kGdpK);
    const int v_off = qc + kc + head * (3 * kGdpV);

    if (tid < B) {
        const float* abr = ab + (size_t) (t0 + tid) * ld_ab;
        sm.s_G[tid] = -__expf(a_log[head]) * softplusf(abr[head] + dt_bias[head]);
        const float* bp = abr + heads + head * 3;
        sm.s_beta[tid * 3 + 0] = 1.0f / (1.0f + __expf(-bp[0]));
        sm.s_beta[tid * 3 + 1] = 1.0f / (1.0f + __expf(-bp[1]));
        sm.s_beta[tid * 3 + 2] = 1.0f / (1.0f + __expf(-bp[2]));
    }

    auto load_raw = [&](int g_off, int n_ch) {
        const int u4_per_row = n_ch >> 3;
        if (t0 >= 3 || state_from_proj) {
            const int tot = (B + 3) * u4_per_row;
            for (int i = tid; i < tot; i += 256) {
                const int r = i / u4_per_row, u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(proj + (int64_t) (t0 - 3 + r) * ld + g_off + u * 8));
            }
        } else {
            for (int r = 0; r < 3; ++r)
                for (int ch = tid; ch < n_ch; ch += 256)
                    sm.u.p1.raw[r][ch] = __bfloat16_as_ushort(__float2bfloat16_rn(conv_state[(size_t) r * cols + g_off + ch]));
            const int tot = B * u4_per_row;
            for (int i = tid; i < tot; i += 256) {
                const int r = i / u4_per_row, u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r + 3][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(proj + (size_t) (t0 + r) * ld + g_off + u * 8));
            }
        }
        __syncthreads();
    };
    auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
    auto conv4 = [&](int g_off, int b, int ch0) -> float4 {
        const float4 x0 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 0][ch0]));
        const float4 x1 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 1][ch0]));
        const float4 x2 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 2][ch0]));
        const float4 x3 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 3][ch0]));
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 0) * 4));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 1) * 4));
        const float4 w2 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 2) * 4));
        const float4 w3 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 3) * 4));
        return make_float4(
            silu(fmaf(x0.x, w0.x, fmaf(x1.x, w0.y, fmaf(x2.x, w0.z, x3.x * w0.w)))),
            silu(fmaf(x0.y, w1.x, fmaf(x1.y, w1.y, fmaf(x2.y, w1.z, x3.y * w1.w)))),
            silu(fmaf(x0.z, w2.x, fmaf(x1.z, w2.y, fmaf(x2.z, w2.z, x3.z * w2.w)))),
            silu(fmaf(x0.w, w3.x, fmaf(x1.w, w3.y, fmaf(x2.w, w3.z, x3.w * w3.w)))));
    };

    load_raw(q_off, 128);
    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) { acc += sm.s_G[b]; sm.s_G[b] = acc; }
    }
    for (int b = warp; b < B; b += kWarps) {
        const float4 v = conv4(q_off, b, lane * 4);
        const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float inv = rsqrtf(ss + 1e-6f) * 0.08838834764831845f;
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        *reinterpret_cast<uint2*>(&sm.u.p1.s_q[b][lane * 4]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();

    load_raw(k_off, 384);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float4 v = conv4(k_off, b, r * 128 + lane * 4);
            const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            const float inv = rsqrtf(ss + 1e-6f);
            const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
            const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
            *reinterpret_cast<uint2*>(&sm.s_k[b * 3 + r][lane * 4]) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
    __syncthreads();

    load_raw(v_off, 192);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int ch0 = r * 64 + lane * 2;
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 0][ch0]);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 1][ch0]);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 2][ch0]);
            const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 3][ch0]);
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 0) * 4));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 1) * 4));
            const float a0 = fmaf(__uint_as_float((u0 & 0xFFFFu) << 16), w0.x,
                                  fmaf(__uint_as_float((u1 & 0xFFFFu) << 16), w0.y,
                                       fmaf(__uint_as_float((u2 & 0xFFFFu) << 16), w0.z,
                                            __uint_as_float((u3 & 0xFFFFu) << 16) * w0.w)));
            const float a1 = fmaf(__uint_as_float(u0 & 0xFFFF0000u), w1.x,
                                  fmaf(__uint_as_float(u1 & 0xFFFF0000u), w1.y,
                                       fmaf(__uint_as_float(u2 & 0xFFFF0000u), w1.z,
                                            __uint_as_float(u3 & 0xFFFF0000u) * w1.w)));
            const float bv = sm.s_beta[b * 3 + r];
            *reinterpret_cast<__half2*>(&sm.s_v[b * 3 + r][lane * 2]) = __floats2half2_rn(silu(a0) * bv, silu(a1) * bv);
        }
    }
    if (B < kWyChunkB) {
        for (int i = M + warp; i < kWyChunkM; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.s_k[i])[lane] = make_uint4(0, 0, 0, 0);
            if (lane < 8) reinterpret_cast<uint4*>(sm.s_v[i])[lane] = make_uint4(0, 0, 0, 0);
        }
        for (int i = B + warp; i < kWyChunkB; i += kWarps)
            if (lane < 16) reinterpret_cast<uint4*>(sm.u.p1.s_q[i])[lane] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    __half* Kd = K_out + hc * (kWyChunkM * kGdpK);
    for (int i = tid; i < 768; i += 256)
        *reinterpret_cast<uint4*>(Kd + (i >> 4) * kGdpK + (i & 15) * 8) =
            *reinterpret_cast<const uint4*>(&sm.s_k[i >> 4][(i & 15) * 8]);
    __half* Vd = V_out + hc * (kWyChunkM * kGdpV);
    for (int i = tid; i < 384; i += 256)
        *reinterpret_cast<uint4*>(Vd + (i >> 3) * kGdpV + (i & 7) * 8) =
            *reinterpret_cast<const uint4*>(&sm.s_v[i >> 3][(i & 7) * 8]);
    __half* Qd = Q_out + hc * (kWyChunkB * kGdpK);
    *reinterpret_cast<uint4*>(Qd + (tid >> 4) * kGdpK + (tid & 15) * 8) =
        *reinterpret_cast<const uint4*>(&sm.u.p2.s_q[tid >> 4][(tid & 15) * 8]);
    const float G_end = sm.s_G[B - 1];
    float* sc_dst = SC_out + hc * kWyScFloats;
    if (tid < 16) {
        sc_dst[tid] = (tid < B) ? __expf(sm.s_G[tid]) : 0.0f;
        sc_dst[16 + tid] = (tid < B) ? __expf(G_end - sm.s_G[tid]) : 0.0f;
    }
    if (tid < 48) sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * __expf(sm.s_G[tid / 3])) : 0.0f;
    if (tid == 0) sc_dst[80] = __expf(G_end);

    for (int tile = warp; tile < 24; tile += kWarps) {
        if (tile < 18) {
            const int mi = tile / 6, nj = tile % 6;
            const int r0 = mi * 16 + group, r1 = r0 + 8, c0 = nj * 8 + tig * 2;
            if (mi * 16 + 15 <= nj * 8) {
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(0.0f, 0.0f);
            } else {
                float acc[4] = {};
                const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k[r0]);
                const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k[r1]);
                const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                    gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
                }
                auto eL = [&](int r, int col, float val) -> float {
                    return (r > col && r < M && col < M)
                        ? (sm.s_beta[r] * __expf(sm.s_G[r / 3] - sm.s_G[col / 3]) * val)
                        : ((r == col) ? 1.0f : 0.0f);
                };
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(eL(r0, c0, acc[0]), eL(r0, c0 + 1, acc[1]));
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(eL(r1, c0, acc[2]), eL(r1, c0 + 1, acc[3]));
            }
        } else {
            const int nj = tile - 18, c0 = nj * 8 + tig * 2;
            float acc[4] = {};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group + 8]);
            const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
            }
            auto eP = [&](int b, int j, float val) -> float {
                return (b < B && j <= b * 3 + 2 && j < M) ? (val * __expf(sm.s_G[b] - sm.s_G[j / 3])) : 0.0f;
            };
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group][c0]) = __floats2half2_rn(eP(group, c0, acc[0]), eP(group, c0 + 1, acc[1]));
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group + 8][c0]) = __floats2half2_rn(eP(group + 8, c0, acc[2]), eP(group + 8, c0 + 1, acc[3]));
        }
    }
    __syncthreads();
    if (tid < 96) {
        const int br = tid / 6, bu = tid - br * 6;
        *reinterpret_cast<uint4*>(P_out + hc * (kWyChunkB * kWyChunkM) + br * kWyChunkM + bu * 8) =
            *reinterpret_cast<const uint4*>(&sm.u.p2.s_P[br][bu * 8]);
    }
    gdp_tri_inv_48(sm.u.p2.s_L16, sm.u.p2.s_T16, sm.s_M16, warp, lane, group, tig);
    __half* Md = M16_out + hc * (kWyChunkM * kWyChunkM);
    for (int i = tid; i < 288; i += 256) {
        const int r = i / 6, u = i - r * 6;
        *reinterpret_cast<uint4*>(Md + r * kWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_M16[r][u * 8]);
    }
    bk::pdl_launch_dependents();
}

struct alignas(16) GdpWyScanBuf {
    __half s_k[kWyChunkM][136];
    __half s_M16[kWyChunkM][56];
    __half s_q[kWyChunkB][136];
    __half s_P[kWyChunkB][56];
    __half s_v[kWyChunkM][32];
    float s_sc[kWyScFloats];
};

struct alignas(16) GdpWyScanSmem {
    GdpWyScanBuf buf[2];
    __half s_T[32][56];
    float s_O[kWyChunkB][33];
    union {
        __half s_S[32][136];
        __half s_VnewT[32][56];
    } u;
};

__global__ void __launch_bounds__(256, 1) gdp_wy_scan_kernel(
    const __half* __restrict__ K_in, const __half* __restrict__ V_in, const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in, const __half* __restrict__ P_in, const float* __restrict__ SC_in,
    float* __restrict__ ssm_state, float* __restrict__ out, int rows, int n_chunks, int heads) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    GdpWyScanSmem& sm = *reinterpret_cast<GdpWyScanSmem*>(smem_raw);
    const int v_blk = blockIdx.x, head = blockIdx.y, v0 = v_blk * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int k_w0 = warp * 16;
    const size_t s_head_base = (size_t) head * kGdpV * kGdpK;

    // Wait for preceding kernel before reading ssm_state via 8-byte streaming loads.
    bk::pdl_wait();
    float S_reg[2][2][4];
#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            const float2 a0 = __ldcs(reinterpret_cast<const float2*>(ssm_state + s_head_base + (size_t) vr * kGdpK + kc));
            const float2 a1 = __ldcs(reinterpret_cast<const float2*>(ssm_state + s_head_base + (size_t) (vr + 8) * kGdpK + kc));
            S_reg[vh][nt][0] = a0.x;
            S_reg[vh][nt][1] = a0.y;
            S_reg[vh][nt][2] = a1.x;
            S_reg[vh][nt][3] = a1.y;
        }

    auto issue_chunk = [&](int c, int slot) {
        GdpWyScanBuf& bf = sm.buf[slot];
        const size_t hc = (size_t) head * n_chunks + c;
        const __half* Kp = K_in + hc * (kWyChunkM * kGdpK);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp16(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp16(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_in + hc * (kWyChunkB * kGdpK) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6, u = tid - r * 6;
            gdp_cp16(&bf.s_P[r][u * 8], P_in + hc * (kWyChunkB * kWyChunkM) + tid * 8);
        }
        if (tid < 192) {
            const int r = tid >> 2, u = tid & 3;
            gdp_cp16(&bf.s_v[r][u * 8], V_in + hc * (kWyChunkM * kGdpV) + r * kGdpV + v0 + u * 8);
        }
        const __half* Mp = M16_in + hc * (kWyChunkM * kWyChunkM);
        gdp_cp16(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp16(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 21) gdp_cp16(&bf.s_sc[tid * 4], SC_in + hc * kWyScFloats + tid * 4);
        gdp_cp_commit();
    };

    issue_chunk(0, 0);
    for (int c = 0; c < n_chunks; ++c) {
        const int cur = c & 1, t_rel = c * kWyChunkB, B = min(kWyChunkB, rows - t_rel);
        if (c + 1 < n_chunks) issue_chunk(c + 1, cur ^ 1);
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kc = k_w0 + nt * 8 + tig * 2;
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group][kc]) = __floats2half2_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group + 8][kc]) = __floats2half2_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        if (c + 1 < n_chunks) gdp_cp_wait<1>();
        else gdp_cp_wait<0>();
        __syncthreads();

        const GdpWyScanBuf& bf = sm.buf[cur];
        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0], sc_w1 = bf.s_sc[32 + r1];
            auto store_t = [&](int vc0, const float (&a)[4]) {
                const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
                const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
                sm.s_T[vc0 + 0][r0] = __float2half(v0f.x - sc_w0 * a[0]);
                sm.s_T[vc0 + 1][r0] = __float2half(v0f.y - sc_w0 * a[1]);
                sm.s_T[vc0 + 0][r1] = __float2half(v1f.x - sc_w1 * a[2]);
                sm.s_T[vc0 + 1][r1] = __float2half(v1f.y - sc_w1 * a[3]);
            };
            store_t(vh * 16 + tig * 2, acc0);
            store_t(vh * 16 + 8 + tig * 2, acc1);
        } else {
            const int vh = warp - 6;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group], g1 = bf.s_sc[group + 8];
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * acc0[0]; sm.s_O[group][vc0 + 1] = g0 * acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc0[2]; sm.s_O[group + 8][vc0 + 1] = g1 * acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * acc1[0]; sm.s_O[group][vc1 + 1] = g0 * acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * acc1[2]; sm.s_O[group + 8][vc1 + 1] = g1 * acc1[3];
        }
        __syncthreads();

        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + 8 + group]);
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half(acc0[0]); sm.u.s_VnewT[vc0 + 1][r0] = __float2half(acc0[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half(acc0[2]); sm.u.s_VnewT[vc0 + 1][r1] = __float2half(acc0[3]);
            sm.u.s_VnewT[vc1 + 0][r0] = __float2half(acc1[0]); sm.u.s_VnewT[vc1 + 1][r0] = __float2half(acc1[1]);
            sm.u.s_VnewT[vc1 + 0][r1] = __float2half(acc1[2]); sm.u.s_VnewT[vc1 + 1][r1] = __float2half(acc1[3]);
        }
        __syncthreads();

        if (warp < 4) {
            const int nj = warp, vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            if (group < B && out)
                *reinterpret_cast<float2*>(out + ((size_t) (t_rel + group) * heads + head) * kGdpV + v0 + vc0) =
                    make_float2(acc[0], acc[1]);
            if (group + 8 < B && out)
                *reinterpret_cast<float2*>(out + ((size_t) (t_rel + group + 8) * heads + head) * kGdpV + v0 + vc0) =
                    make_float2(acc[2], acc[3]);
        }

        const float cdec = bf.s_sc[80];
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                S_reg[vh][nt][0] *= cdec; S_reg[vh][nt][1] *= cdec;
                S_reg[vh][nt][2] *= cdec; S_reg[vh][nt][3] *= cdec;
            }
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2, i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t* vr10 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group]);
            const uint32_t* vr11 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
            const uint32_t af1[4] = {vr10[ks * 8 + tig], vr11[ks * 8 + tig], vr10[ks * 8 + 4 + tig], vr11[ks * 8 + 4 + tig]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                gdp_mma_f16(S_reg[0][nt], af0, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
                gdp_mma_f16(S_reg[1][nt], af1, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            __stcs(reinterpret_cast<float2*>(ssm_state + s_head_base + (size_t) vr * kGdpK + kc),
                   make_float2(S_reg[vh][nt][0], S_reg[vh][nt][1]));
            __stcs(reinterpret_cast<float2*>(ssm_state + s_head_base + (size_t) (vr + 8) * kGdpK + kc),
                   make_float2(S_reg[vh][nt][2], S_reg[vh][nt][3]));
        }
    bk::pdl_launch_dependents();
}

// ---- Persistent 4*heads-CTA L2-ring WY prefill with fused gate + RMSNorm + 128x4 MXFP8 (0 ULP) ------------------------

constexpr int kWyRingSlots = 8;
constexpr int kWyRingMaxHeads = 64;

struct alignas(256) GdpWyRingFlags {
    uint32_t ready[kWyRingMaxHeads][kWyRingSlots];
    uint32_t done[2][kWyRingMaxHeads][kWyRingSlots];
    uint32_t ss_ready[2][kWyRingMaxHeads][2];
    float ss[2][kWyRingMaxHeads][2][kWyChunkB];
};

struct alignas(16) GdpWyScanRingSmem {
    GdpWyScanBuf buf;
    __half s_T[32][56];
    float s_O[kWyChunkB][33];
    uint16_t s_gate[kWyChunkB][32];
    float s_ss[kWyChunkB];
    union {
        __half s_S[32][136];
        __half s_VnewT[32][56];
    } u;
};

union alignas(16) GdpWyRingSmem {
    GdpWyPrepSmem prep;
    GdpWyScanRingSmem scan;
};
static_assert(sizeof(GdpWyRingSmem) <= 49152, "GdpWyRingSmem fits 2 CTAs/SM");

__device__ __forceinline__ void gdp_cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ uint32_t wy_ld_acq(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void wy_st_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ size_t sf_idx_128x4_wy(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

__global__ void __launch_bounds__(256, 2) gdp_wy_ring_96cta_kernel(
    const uint16_t* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, const float* __restrict__ ab, int64_t ld_ab,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, float eps,
    __half* __restrict__ K_ring, __half* __restrict__ V_ring, __half* __restrict__ M16_ring,
    __half* __restrict__ Q_ring, __half* __restrict__ P_ring, float* __restrict__ SC_ring,
    GdpWyRingFlags* __restrict__ flags, float* __restrict__ ssm_state,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
    int rows, int n_chunks, int heads, int row_off) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    GdpWyRingSmem& rsm = *reinterpret_cast<GdpWyRingSmem*>(smem_raw);
    const int role = blockIdx.x;   // 0,1 = scan (v0=0,32); 2,3 = prep (even/odd chunks)
    const int head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int qc = heads * kGdpK, kc = heads * 3 * kGdpK, cols = qc + kc + heads * 3 * kGdpV;

    bk::pdl_wait();

    if (role >= 2) {
        GdpWyPrepSmem& sm = rsm.prep;
        constexpr int kWarps = 8;
        const int q_off = head * kGdpK;
        const int k_off = qc + head * (3 * kGdpK);
        const int v_off = qc + kc + head * (3 * kGdpV);
        auto silu = [](float x) -> float { return __fdividef(x, 1.0f + __expf(-x)); };
        auto conv4 = [&](int g_off, int b, int ch0) -> float4 {
            const float4 x0 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 0][ch0]));
            const float4 x1 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 1][ch0]));
            const float4 x2 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 2][ch0]));
            const float4 x3 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 3][ch0]));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 0) * 4));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 1) * 4));
            const float4 w2 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 2) * 4));
            const float4 w3 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 3) * 4));
            return make_float4(
                silu(fmaf(x0.x, w0.x, fmaf(x1.x, w0.y, fmaf(x2.x, w0.z, x3.x * w0.w)))),
                silu(fmaf(x0.y, w1.x, fmaf(x1.y, w1.y, fmaf(x2.y, w1.z, x3.y * w1.w)))),
                silu(fmaf(x0.z, w2.x, fmaf(x1.z, w2.y, fmaf(x2.z, w2.z, x3.z * w2.w)))),
                silu(fmaf(x0.w, w3.x, fmaf(x1.w, w3.y, fmaf(x2.w, w3.z, x3.w * w3.w)))));
        };

        for (int chunk = role - 2; chunk < n_chunks; chunk += 2) {
            const int slot = chunk & (kWyRingSlots - 1);
            if (chunk >= kWyRingSlots) {
                const uint32_t need = (uint32_t) (chunk - kWyRingSlots + 1);
                if (tid == 0) {
                    while (wy_ld_acq(&flags->done[0][head][slot]) < need ||
                           wy_ld_acq(&flags->done[1][head][slot]) < need) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        __nanosleep(32);
#endif
                    }
                }
                __syncthreads();
            }
            const int t0 = chunk * kWyChunkB;
            const int B = min(kWyChunkB, rows - t0);
            const int M = B * 3;
            const size_t hc = (size_t) head * kWyRingSlots + slot;

            auto issue_raw = [&](int g_off, int n_ch, int dst_col) {
                const int u4_per_row = n_ch >> 3;
                if (t0 >= 3) {
                    const int tot = (B + 3) * u4_per_row;
                    for (int i = tid; i < tot; i += 256) {
                        const int r = i / u4_per_row, u = i - r * u4_per_row;
                        gdp_cp16_cg(&sm.u.p1.raw[r][dst_col + u * 8],
                                    proj + (int64_t) (t0 - 3 + r) * ld + g_off + u * 8);
                    }
                } else {
                    for (int r = 0; r < 3; ++r)
                        for (int ch = tid; ch < n_ch; ch += 256)
                            sm.u.p1.raw[r][dst_col + ch] =
                                __bfloat16_as_ushort(__float2bfloat16_rn(conv_state[(size_t) r * cols + g_off + ch]));
                    const int tot = B * u4_per_row;
                    for (int i = tid; i < tot; i += 256) {
                        const int r = i / u4_per_row, u = i - r * u4_per_row;
                        gdp_cp16_cg(&sm.u.p1.raw[r + 3][dst_col + u * 8],
                                    proj + (size_t) (t0 + r) * ld + g_off + u * 8);
                    }
                }
            };

            // Pass A: overlap Q (cols 0..127) + V (cols 128..319) cp.async with warp-scan s_G / s_beta!
            issue_raw(q_off, 128, 0);
            issue_raw(v_off, 192, 128);
            gdp_cp_commit();
            if (warp == 0) {
                float gval = 0.0f;
                if (lane < B) {
                    const float* abr = ab + (size_t) (t0 + lane) * ld_ab;
                    gval = -__expf(a_log[head]) * softplusf(abr[head] + dt_bias[head]);
                    const float* bp = abr + heads + head * 3;
                    sm.s_beta[lane * 3 + 0] = __fdividef(1.0f, 1.0f + __expf(-bp[0]));
                    sm.s_beta[lane * 3 + 1] = __fdividef(1.0f, 1.0f + __expf(-bp[1]));
                    sm.s_beta[lane * 3 + 2] = __fdividef(1.0f, 1.0f + __expf(-bp[2]));
                }
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, gval, off);
                    if (lane >= off && lane < 16) gval += prev;
                }
                if (lane < kWyChunkB) sm.s_G[lane] = gval;
            }
            gdp_cp_wait<0>();
            __syncthreads();

            for (int b = warp; b < B; b += kWarps) {
                const float4 v = conv4(q_off, b, lane * 4);
                const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
                const float inv = rsqrtf(ss + 1e-6f) * 0.08838834764831845f;
                const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
                const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
                *reinterpret_cast<uint2*>(&sm.u.p1.s_q[b][lane * 4]) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
            for (int b = warp; b < B; b += kWarps) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int ch0 = r * 64 + lane * 2;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 0][128 + ch0]);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 1][128 + ch0]);
                    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 2][128 + ch0]);
                    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 3][128 + ch0]);
                    const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 0) * 4));
                    const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 1) * 4));
                    const float a0 = fmaf(__uint_as_float((u0 & 0xFFFFu) << 16), w0.x,
                                          fmaf(__uint_as_float((u1 & 0xFFFFu) << 16), w0.y,
                                               fmaf(__uint_as_float((u2 & 0xFFFFu) << 16), w0.z,
                                                    __uint_as_float((u3 & 0xFFFFu) << 16) * w0.w)));
                    const float a1 = fmaf(__uint_as_float(u0 & 0xFFFF0000u), w1.x,
                                          fmaf(__uint_as_float(u1 & 0xFFFF0000u), w1.y,
                                               fmaf(__uint_as_float(u2 & 0xFFFF0000u), w1.z,
                                                    __uint_as_float(u3 & 0xFFFF0000u) * w1.w)));
                    const float bv = sm.s_beta[b * 3 + r];
                    *reinterpret_cast<__half2*>(&sm.s_v[b * 3 + r][lane * 2]) = __floats2half2_rn(silu(a0) * bv, silu(a1) * bv);
                }
            }
            if (B < kWyChunkB) {
                for (int i = M + warp; i < kWyChunkM; i += kWarps)
                    if (lane < 8) reinterpret_cast<uint4*>(sm.s_v[i])[lane] = make_uint4(0, 0, 0, 0);
                for (int i = B + warp; i < kWyChunkB; i += kWarps)
                    if (lane < 16) reinterpret_cast<uint4*>(sm.u.p1.s_q[i])[lane] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            // Pass B: issue K cp.async while overlapping V_ring, Q_ring, and SC_ring writes!
            issue_raw(k_off, 384, 0);
            gdp_cp_commit();
            __half* Vd = V_ring + hc * (kWyChunkM * kGdpV);
            for (int i = tid; i < 384; i += 256)
                *reinterpret_cast<uint4*>(Vd + (i >> 3) * kGdpV + (i & 7) * 8) =
                    *reinterpret_cast<const uint4*>(&sm.s_v[i >> 3][(i & 7) * 8]);
            __half* Qd = Q_ring + hc * (kWyChunkB * kGdpK);
            *reinterpret_cast<uint4*>(Qd + (tid >> 4) * kGdpK + (tid & 15) * 8) =
                *reinterpret_cast<const uint4*>(&sm.u.p1.s_q[tid >> 4][(tid & 15) * 8]);
            const float G_end = sm.s_G[B - 1];
            float* sc_dst = SC_ring + hc * kWyScFloats;
            if (tid < 16) {
                sc_dst[tid] = (tid < B) ? __expf(sm.s_G[tid]) : 0.0f;
                sc_dst[16 + tid] = (tid < B) ? __expf(G_end - sm.s_G[tid]) : 0.0f;
            }
            if (tid < 48) sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * __expf(sm.s_G[tid / 3])) : 0.0f;
            if (tid == 0) sc_dst[80] = __expf(G_end);
            gdp_cp_wait<0>();
            __syncthreads();

            for (int b = warp; b < B; b += kWarps) {
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float4 v = conv4(k_off, b, r * 128 + lane * 4);
                    const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
                    const float inv = rsqrtf(ss + 1e-6f);
                    const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
                    const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
                    *reinterpret_cast<uint2*>(&sm.s_k[b * 3 + r][lane * 4]) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                }
            }
            if (B < kWyChunkB) {
                for (int i = M + warp; i < kWyChunkM; i += kWarps)
                    if (lane < 16) reinterpret_cast<uint4*>(sm.s_k[i])[lane] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            // Precompute 16x16 decay table (1 thread per entry -> zero __expf in L16/P matmuls) and write K_ring.
            {
                const int dr = tid >> 4, dc = tid & 15;
                sm.u.p2.s_decay[dr][dc] = (dc <= dr && dr < B) ? __expf(sm.s_G[dr] - sm.s_G[dc]) : 0.0f;
            }
            __half* Kd = K_ring + hc * (kWyChunkM * kGdpK);
            for (int i = tid; i < 768; i += 256)
                *reinterpret_cast<uint4*>(Kd + (i >> 4) * kGdpK + (i & 15) * 8) =
                    *reinterpret_cast<const uint4*>(&sm.s_k[i >> 4][(i & 15) * 8]);
            __syncthreads();

            for (int tile = warp; tile < 24; tile += kWarps) {
                if (tile < 18) {
                    const int mi = tile / 6, nj = tile % 6;
                    const int r0 = mi * 16 + group, r1 = r0 + 8, c0 = nj * 8 + tig * 2;
                    if (mi * 16 + 15 <= nj * 8) {
                        *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(0.0f, 0.0f);
                        *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(0.0f, 0.0f);
                    } else {
                        float acc[4] = {};
                        const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k[r0]);
                        const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k[r1]);
                        const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                            gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
                        }
                        auto eL = [&](int r, int col, float val) -> float {
                            return (r > col && r < M && col < M)
                                ? (sm.s_beta[r] * sm.u.p2.s_decay[r / 3][col / 3] * val)
                                : ((r == col) ? 1.0f : 0.0f);
                        };
                        *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(eL(r0, c0, acc[0]), eL(r0, c0 + 1, acc[1]));
                        *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(eL(r1, c0, acc[2]), eL(r1, c0 + 1, acc[3]));
                    }
                } else {
                    const int nj = tile - 18, c0 = nj * 8 + tig * 2;
                    float acc[4] = {};
                    const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group]);
                    const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group + 8]);
                    const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                        gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
                    }
                    auto eP = [&](int b, int j, float val) -> float {
                        return (b < B && j <= b * 3 + 2 && j < M) ? (val * sm.u.p2.s_decay[b][j / 3]) : 0.0f;
                    };
                    *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group][c0]) = __floats2half2_rn(eP(group, c0, acc[0]), eP(group, c0 + 1, acc[1]));
                    *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group + 8][c0]) = __floats2half2_rn(eP(group + 8, c0, acc[2]), eP(group + 8, c0 + 1, acc[3]));
                }
            }
            __syncthreads();
            if (tid < 96) {
                const int br = tid / 6, bu = tid - br * 6;
                *reinterpret_cast<uint4*>(P_ring + hc * (kWyChunkB * kWyChunkM) + br * kWyChunkM + bu * 8) =
                    *reinterpret_cast<const uint4*>(&sm.u.p2.s_P[br][bu * 8]);
            }
            gdp_tri_inv_48(sm.u.p2.s_L16, sm.u.p2.s_T16, sm.s_M16, warp, lane, group, tig);
            __half* Md = M16_ring + hc * (kWyChunkM * kWyChunkM);
            for (int i = tid; i < 288; i += 256) {
                const int r = i / 6, u = i - r * 6;
                *reinterpret_cast<uint4*>(Md + r * kWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_M16[r][u * 8]);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
            __threadfence();
#endif
            __syncthreads();
            if (tid == 0) wy_st_rel(&flags->ready[head][slot], (uint32_t) (chunk + 1));
            __syncthreads();
        }
        return;
    }

    // Scan CTA (role == 0 -> v0 = 0..31, role == 1 -> v0 = 32..63)
    GdpWyScanRingSmem& sm = rsm.scan;
    const int v_blk = role, v0 = v_blk * 32;
    const int k_w0 = warp * 16;
    const size_t s_head_base = (size_t) head * kGdpV * kGdpK;
    const float wn = norm_w[head * kGdpV + v0 + lane];
    const uint16_t* const gate_base = proj + cols + (size_t) head * kGdpV + v0;
    const int kb_total = heads * (kGdpV >> 5);
    const int kb_this = head * (kGdpV >> 5) + v_blk;

    float S_reg[2][2][4];
#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc_i = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            const float2 a0 = __ldcs(reinterpret_cast<const float2*>(ssm_state + s_head_base + (size_t) vr * kGdpK + kc_i));
            const float2 a1 = __ldcs(reinterpret_cast<const float2*>(ssm_state + s_head_base + (size_t) (vr + 8) * kGdpK + kc_i));
            S_reg[vh][nt][0] = a0.x; S_reg[vh][nt][1] = a0.y;
            S_reg[vh][nt][2] = a1.x; S_reg[vh][nt][3] = a1.y;
        }

    for (int c = 0; c < n_chunks; ++c) {
        const int slot = c & (kWyRingSlots - 1);
        const int t_rel = c * kWyChunkB;
        const int B = min(kWyChunkB, rows - t_rel);
        const size_t hc = (size_t) head * kWyRingSlots + slot;

        // Pack S_reg -> sm.u.s_S while waiting on Prep CTA for chunk c.
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kc_i = k_w0 + nt * 8 + tig * 2;
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group][kc_i]) = __floats2half2_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group + 8][kc_i]) = __floats2half2_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        if (tid == 0) {
            while (wy_ld_acq(&flags->ready[head][slot]) < (uint32_t) (c + 1)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        __syncthreads();

        GdpWyScanBuf& bf = sm.buf;
        const __half* Kp = K_ring + hc * (kWyChunkM * kGdpK);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp16_cg(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp16_cg(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_ring + hc * (kWyChunkB * kGdpK) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6, u = tid - r * 6;
            gdp_cp16_cg(&bf.s_P[r][u * 8], P_ring + hc * (kWyChunkB * kWyChunkM) + tid * 8);
        }
        if (tid < 192) {
            const int r = tid >> 2, u = tid & 3;
            gdp_cp16_cg(&bf.s_v[r][u * 8], V_ring + hc * (kWyChunkM * kGdpV) + r * kGdpV + v0 + u * 8);
        }
        const __half* Mp = M16_ring + hc * (kWyChunkM * kWyChunkM);
        gdp_cp16_cg(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp16_cg(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 21) gdp_cp16_cg(&bf.s_sc[tid * 4], SC_ring + hc * kWyScFloats + tid * 4);
        if (tid < 64) {
            const int gr = tid >> 2, gu = tid & 3;
            if (gr < B) gdp_cp16_cg(&sm.s_gate[gr][gu * 8], gate_base + (size_t) (t_rel + gr) * ld + gu * 8);
        }
        gdp_cp_commit();
        gdp_cp_wait<0>();
        __syncthreads();
        // Release ring slot immediately once copied into smem so Prep CTA can overlap chunk c+4!
        if (tid == 0) wy_st_rel(&flags->done[v_blk][head][slot], (uint32_t) (c + 1));

        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0], sc_w1 = bf.s_sc[32 + r1];
            auto store_t = [&](int vc0, const float (&a)[4]) {
                const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
                const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
                sm.s_T[vc0 + 0][r0] = __float2half(v0f.x - sc_w0 * a[0]);
                sm.s_T[vc0 + 1][r0] = __float2half(v0f.y - sc_w0 * a[1]);
                sm.s_T[vc0 + 0][r1] = __float2half(v1f.x - sc_w1 * a[2]);
                sm.s_T[vc0 + 1][r1] = __float2half(v1f.y - sc_w1 * a[3]);
            };
            store_t(vh * 16 + tig * 2, acc0);
            store_t(vh * 16 + 8 + tig * 2, acc1);
        } else {
            const int vh = warp - 6;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group], g1 = bf.s_sc[group + 8];
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * acc0[0]; sm.s_O[group][vc0 + 1] = g0 * acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc0[2]; sm.s_O[group + 8][vc0 + 1] = g1 * acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * acc1[0]; sm.s_O[group][vc1 + 1] = g0 * acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * acc1[2]; sm.s_O[group + 8][vc1 + 1] = g1 * acc1[3];
        }
        __syncthreads();

        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + 8 + group]);
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half(acc0[0]); sm.u.s_VnewT[vc0 + 1][r0] = __float2half(acc0[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half(acc0[2]); sm.u.s_VnewT[vc0 + 1][r1] = __float2half(acc0[3]);
            sm.u.s_VnewT[vc1 + 0][r0] = __float2half(acc1[0]); sm.u.s_VnewT[vc1 + 1][r0] = __float2half(acc1[1]);
            sm.u.s_VnewT[vc1 + 0][r1] = __float2half(acc1[2]); sm.u.s_VnewT[vc1 + 1][r1] = __float2half(acc1[3]);
        }
        __syncthreads();

        if (warp < 4) {
            const int nj = warp, vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            sm.s_O[group][vc0 + 0] = acc[0]; sm.s_O[group][vc0 + 1] = acc[1];
            sm.s_O[group + 8][vc0 + 0] = acc[2]; sm.s_O[group + 8][vc0 + 1] = acc[3];
        }
        __syncthreads();

        // Publish ss_half BEFORE S_reg update so cross-CTA ss_ready latency overlaps all 24 FP16 MMAs!
        const int ss_slot = c & 1;
        float t_val[2] = {0.0f, 0.0f};
        float ss_half[2] = {0.0f, 0.0f};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = warp + p * 8;
            if (r < B) {
                const float g = __bfloat162float(__ushort_as_bfloat16(sm.s_gate[r][lane]));
                t_val[p] = sm.s_O[r][lane] * __fdividef(g, 1.0f + __expf(-g));
                ss_half[p] = warp_sum(t_val[p] * t_val[p]);
                if (lane == 0) sm.s_ss[r] = ss_half[p];
            }
        }
        __syncthreads();
        // Thread 0 publishes all 16 ss floats + ss_ready in program order (zero cross-thread GPU fence needed).
        if (tid == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                __stcg(reinterpret_cast<float4*>(&flags->ss[v_blk][head][ss_slot][q * 4]),
                       *reinterpret_cast<const float4*>(&sm.s_ss[q * 4]));
            }
            wy_st_rel(&flags->ss_ready[v_blk][head][ss_slot], (uint32_t) (c + 1));
        }

        const float cdec = bf.s_sc[80];
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                S_reg[vh][nt][0] *= cdec; S_reg[vh][nt][1] *= cdec;
                S_reg[vh][nt][2] *= cdec; S_reg[vh][nt][3] *= cdec;
            }
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2, i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t* vr10 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group]);
            const uint32_t* vr11 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
            const uint32_t af1[4] = {vr10[ks * 8 + tig], vr11[ks * 8 + tig], vr10[ks * 8 + 4 + tig], vr11[ks * 8 + 4 + tig]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                gdp_mma_f16(S_reg[0][nt], af0, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
                gdp_mma_f16(S_reg[1][nt], af1, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
            }
        }

        if (tid == 0) {
            while (wy_ld_acq(&flags->ss_ready[v_blk ^ 1][head][ss_slot]) < (uint32_t) (c + 1)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = warp + p * 8;
            if (r < B) {
                const float ss_other = __ldcg(&flags->ss[v_blk ^ 1][head][ss_slot][r]);
                const float inv = 1.0f / sqrtf((ss_half[p] + ss_other) * (1.0f / (float) kGdpV) + eps);
                const float v = t_val[p] * inv * wn;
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
                __stcs(&codes[((size_t) (t_rel + r) * heads + head) * kGdpV + v0 + lane],
                       (uint8_t) __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3));
                if (lane == 0) __stcs(&scales[sf_idx_128x4_wy(row_off + t_rel + r, kb_this, kb_total)], sb);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc_i = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            __stcs(reinterpret_cast<float2*>(ssm_state + s_head_base + (size_t) vr * kGdpK + kc_i),
                   make_float2(S_reg[vh][nt][0], S_reg[vh][nt][1]));
            __stcs(reinterpret_cast<float2*>(ssm_state + s_head_base + (size_t) (vr + 8) * kGdpK + kc_i),
                   make_float2(S_reg[vh][nt][2], S_reg[vh][nt][3]));
        }
    bk::pdl_launch_dependents();
}

}  // namespace

size_t gdp_wy_scratch_bytes(int rows, int heads) {
    const size_t hc = (size_t) heads * (size_t) ((rows + kWyChunkB - 1) / kWyChunkB);
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    return a256(hc * kWyChunkM * kGdpK * sizeof(__half)) + a256(hc * kWyChunkM * kGdpV * sizeof(__half)) +
           a256(hc * kWyChunkM * kWyChunkM * sizeof(__half)) + a256(hc * kWyChunkB * kGdpK * sizeof(__half)) +
           a256(hc * kWyChunkB * kWyChunkM * sizeof(__half)) + a256(hc * kWyScFloats * sizeof(float));
}

size_t gdp_wy_ring_scratch_bytes(int heads) {
    const size_t hc = (size_t) heads * kWyRingSlots;
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    return a256(sizeof(GdpWyRingFlags)) +
           a256(hc * kWyChunkM * kGdpK * sizeof(__half)) + a256(hc * kWyChunkM * kGdpV * sizeof(__half)) +
           a256(hc * kWyChunkM * kWyChunkM * sizeof(__half)) + a256(hc * kWyChunkB * kGdpK * sizeof(__half)) +
           a256(hc * kWyChunkB * kWyChunkM * sizeof(__half)) + a256(hc * kWyScFloats * sizeof(float));
}

bool gdp_wy_prefill_ring_mxfp8_bf16(const uint16_t* proj, int64_t ld, const float* conv_w, const float* conv_state,
                                    const float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                                    const float* norm_w, float eps, float* state, int rows, const GdpShape& s,
                                    uint8_t* codes, uint8_t* scales, int row_off, void* scratch, size_t scratch_bytes,
                                    void* stream) {
    if (rows <= 0 || s.heads <= 0 || s.heads > kWyRingMaxHeads || s.conv != 4 || s.n != 3) return false;
    const int n_chunks = (rows + kWyChunkB - 1) / kWyChunkB;
    if (n_chunks < 4 || scratch == nullptr || scratch_bytes < gdp_wy_ring_scratch_bytes(s.heads)) return false;

    static const bool env_on = [] {
        const char* e = std::getenv("MISTRAL5_GDP_RING");
        return !e || e[0] != '0';
    }();
    if (!env_on) return false;

    static int cached_dev = -1, cached_cap = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != cached_dev) {
        cudaFuncSetAttribute(gdp_wy_ring_96cta_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GdpWyRingSmem));
        int occ = 0, num_sms = 0;
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gdp_wy_ring_96cta_kernel, 256, sizeof(GdpWyRingSmem));
        cached_cap = (occ >= 2) ? (num_sms * occ) : 0;
        cached_dev = dev;
    }
    if (cached_cap < 4 * s.heads) return false;

    const cudaStream_t st = (cudaStream_t) stream;
    const size_t hc = (size_t) s.heads * kWyRingSlots;
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    auto* base = static_cast<uint8_t*>(scratch);
    auto* flags = reinterpret_cast<GdpWyRingFlags*>(base);
    base += a256(sizeof(GdpWyRingFlags));
    auto* K_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpK * sizeof(__half));
    auto* V_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpV * sizeof(__half));
    auto* M16_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kWyChunkM * sizeof(__half));
    auto* Q_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kGdpK * sizeof(__half));
    auto* P_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kWyChunkM * sizeof(__half));
    auto* SC_buf = reinterpret_cast<float*>(base);

    cudaMemsetAsync(flags, 0, sizeof(GdpWyRingFlags), st);
    bk::launch_pdl(gdp_wy_ring_96cta_kernel, dim3(4u, (unsigned) s.heads), dim3(256), sizeof(GdpWyRingSmem), st,
                   proj, ld, conv_w, conv_state, ab, ld_ab, a_log, dt_bias, norm_w, eps,
                   K_buf, V_buf, M16_buf, Q_buf, P_buf, SC_buf, flags, state,
                   codes, scales, rows, n_chunks, s.heads, row_off);
    check("gdp_wy_prefill_ring_mxfp8_bf16");
    return true;
}

void gdp_wy_prefill_bf16(const uint16_t* proj, int64_t ld, const float* conv_w, const float* conv_state,
                         const float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                         float* state, int rows, const GdpShape& s, float* out, void* scratch, void* stream,
                         bool state_from_proj) {
    if (rows <= 0) return;
    const int n_chunks = (rows + kWyChunkB - 1) / kWyChunkB;
    const size_t hc = (size_t) s.heads * (size_t) n_chunks;
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    auto* base = static_cast<uint8_t*>(scratch);
    auto* K_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpK * sizeof(__half));
    auto* V_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpV * sizeof(__half));
    auto* M16_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kWyChunkM * sizeof(__half));
    auto* Q_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kGdpK * sizeof(__half));
    auto* P_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kWyChunkM * sizeof(__half));
    auto* SC_buf = reinterpret_cast<float*>(base);
    const cudaStream_t st = (cudaStream_t) stream;
    static bool scan_attr = false;
    if (!scan_attr) {
        cudaFuncSetAttribute(gdp_wy_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GdpWyScanSmem));
        scan_attr = true;
    }
    bk::launch_pdl(gdp_wy_prep_kernel, dim3((unsigned) n_chunks, (unsigned) s.heads), dim3(256), 0, st,
                   proj, ld, conv_w, conv_state, ab, ld_ab, a_log, dt_bias, K_buf, V_buf, M16_buf, Q_buf, P_buf, SC_buf,
                   rows, n_chunks, s.heads, state_from_proj ? 1 : 0);
    bk::launch_pdl(gdp_wy_scan_kernel, dim3(2u, (unsigned) s.heads), dim3(256), sizeof(GdpWyScanSmem), st,
                   K_buf, V_buf, M16_buf, Q_buf, P_buf, SC_buf, state, out, rows, n_chunks, s.heads);
    check("gdp_wy_prefill_bf16");
}


void gdp_conv_commit_bf16(const uint16_t* in, int64_t ld, float* state, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0 || s.conv != 4) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_bf16_t4_kernel<<<(unsigned) ((cols + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        in, ld, state, rows, cols);
    check("gdp_conv_commit_bf16");
}

}  // namespace basalt::models::mistral5
