// src/models/mistral5/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (basalt/models/mistral5/kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, float* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch, row = 3 * per;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        const int c = i / per, rem = i % per, ky = rem / patch, kx = rem % patch;
        out[(size_t) r * row + i] = planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx];
    }
}

__device__ __forceinline__ void cubic_weights_f(float x, float w[4]) {
    constexpr float A = -0.75f;
    w[0] = ((A * (x + 1.f) - 5.f * A) * (x + 1.f) + 8.f * A) * (x + 1.f) - 4.f * A;
    w[1] = ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f;
    w[2] = ((A + 2.f) * (1.f - x) - (A + 3.f)) * (1.f - x) * (1.f - x) + 1.f;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

__global__ void bicubic_horiz_kernel(const uint8_t* __restrict__ rgb, int src_w, int src_h, int dst_w,
                                     float* __restrict__ horiz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    const float sx = (float) (((double) x + 0.5) * ((double) src_w / (double) dst_w) - 0.5);
    const int ix = (int) floorf(sx);
    float w[4];
    cubic_weights_f(sx - (float) ix, w);
    const int x0 = max(0, min(src_w - 1, ix - 1));
    const int x1 = max(0, min(src_w - 1, ix));
    const int x2 = max(0, min(src_w - 1, ix + 1));
    const int x3 = max(0, min(src_w - 1, ix + 2));
    const uint8_t* row = rgb + (size_t) y * src_w * 3;
    const size_t plane = (size_t) src_h * dst_w;
    const size_t off = (size_t) y * dst_w + x;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        horiz[(size_t) c * plane + off] = w[0] * (float) row[x0 * 3 + c] + w[1] * (float) row[x1 * 3 + c] +
                                          w[2] * (float) row[x2 * 3 + c] + w[3] * (float) row[x3 * 3 + c];
    }
}

__global__ void rgb_identity_patches_kernel(const uint8_t* __restrict__ rgb, int gx, int gy, int patch,
                                            float* __restrict__ out) {
    constexpr float kInvS[3] = {1.f / (255.f * 0.26862954f), 1.f / (255.f * 0.26130258f), 1.f / (255.f * 0.27577711f)};
    constexpr float kBias[3] = {-0.48145466f / 0.26862954f, -0.4578275f / 0.26130258f, -0.40821073f / 0.27577711f};
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int dst_w = gx * patch, per = patch * patch, row = 3 * per;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        const int c = i / per, rem = i % per, ky = rem / patch, kx = rem % patch;
        const int y = py * patch + ky, x = px * patch + kx;
        out[(size_t) r * row + i] = (float) rgb[((size_t) y * dst_w + x) * 3 + c] * kInvS[c] + kBias[c];
    }
}

__global__ void bicubic_vert_patches_kernel(const float* __restrict__ horiz, int src_h, int gx, int gy, int patch,
                                            float* __restrict__ out) {
    constexpr float kInvS[3] = {1.f / (255.f * 0.26862954f), 1.f / (255.f * 0.26130258f), 1.f / (255.f * 0.27577711f)};
    constexpr float kBias[3] = {-0.48145466f / 0.26862954f, -0.4578275f / 0.26130258f, -0.40821073f / 0.27577711f};
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int dst_w = gx * patch, dst_h = gy * patch, per = patch * patch, row = 3 * per;
    const size_t plane = (size_t) src_h * dst_w;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        const int c = i / per, rem = i % per, ky = rem / patch, kx = rem % patch;
        const int y = py * patch + ky, x = px * patch + kx;
        const float sy = (float) (((double) y + 0.5) * ((double) src_h / (double) dst_h) - 0.5);
        const int iy = (int) floorf(sy);
        float w[4];
        cubic_weights_f(sy - (float) iy, w);
        const int y0 = max(0, min(src_h - 1, iy - 1));
        const int y1 = max(0, min(src_h - 1, iy));
        const int y2 = max(0, min(src_h - 1, iy + 1));
        const int y3 = max(0, min(src_h - 1, iy + 2));
        const float* hp = horiz + (size_t) c * plane + x;
        const float acc = w[0] * hp[(size_t) y0 * dst_w] + w[1] * hp[(size_t) y1 * dst_w] +
                          w[2] * hp[(size_t) y2 * dst_w] + w[3] * hp[(size_t) y3 * dst_w];
        out[(size_t) r * row + i] = acc * kInvS[c] + kBias[c];
    }
}

__global__ void rms_bf16_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                                uint16_t* __restrict__ out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    uint16_t* orow = out + (size_t) blockIdx.x * n;
    float ss = 0.f;
    if ((n & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        uint2* o4 = reinterpret_cast<uint2*>(orow);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i], wt = w4[i];
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x * inv * wt.x, v.y * inv * wt.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(v.z * inv * wt.z, v.w * inv * wt.w);
            o4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = to_bf16(xr[i] * inv * w[i]);
}

template<typename SrcT>
__global__ void qkv_rope_kernel_t(const SrcT* __restrict__ qkv, int gx, int heads, int hd, float theta,
                                  uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int r = blockIdx.x, part = blockIdx.y, W = heads * hd;
    const SrcT* src = qkv + (size_t) r * 3 * W + (size_t) part * W;
    uint16_t* dst = (part == 0 ? q : part == 1 ? k : v) + (size_t) r * W;
    if (part == 2) {
        if constexpr (sizeof(SrcT) == 2) {
            if ((W & 7) == 0) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                const int n8 = W >> 3;
                for (int i = threadIdx.x; i < n8; i += blockDim.x) d4[i] = s4[i];
                return;
            }
            for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = src[i];
            return;
        } else {
            for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = to_bf16(src[i]);
            return;
        }
    }
    const int half = hd / 2;
    const float y = (float) (r / gx), x = (float) (r % gx);
    __shared__ float s_sin[128];
    __shared__ float s_cos[128];
    if (half <= 128) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const int m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
            const float f = (float) pow((double) theta, -2.0 * m / hd);
            const float ang = (i < half / 2 ? y : x) * f;
            sincosf(ang, &s_sin[i], &s_cos[i]);
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        const int i = j % half;   // the pair within its head
        float sn, cs;
        if (half <= 128) {
            sn = s_sin[i];
            cs = s_cos[i];
        } else {
            const int m = i < half / 2 ? 2 * i : 2 * (i - half / 2) + 1;
            const float f = (float) pow((double) theta, -2.0 * m / hd);
            sincosf((i < half / 2 ? y : x) * f, &sn, &cs);
        }
        float a, b;
        if constexpr (sizeof(SrcT) == 2) {
            const __nv_bfloat162 ab = *reinterpret_cast<const __nv_bfloat162*>(src + 2 * j);
            const float2 fab = __bfloat1622float2(ab);
            a = fab.x;
            b = fab.y;
        } else {
            a = src[2 * j];
            b = src[2 * j + 1];
        }
        const __nv_bfloat162 o = __floats2bfloat162_rn(a * cs - b * sn, a * sn + b * cs);
        *reinterpret_cast<__nv_bfloat162*>(dst + 2 * j) = o;
    }
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void) r0; (void) r1; (void) r2; (void) r3; (void) addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void) r0; (void) r1; (void) r2; (void) r3; (void) addr;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Bidirectional FlashAttention-2 for Pixtral (hd == 64): Br=64 (4 warps x 16 rows), Bc=64, 18 KiB SMEM, 0 DRAM scratch.
constexpr int kFaBr = 64, kFaBc = 64, kFaHd = 64, kFaLd = 72;
__global__ void __launch_bounds__(128, 4)
flash_attn_hd64_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                       int n, int heads, float scale, uint16_t* __restrict__ out) {
    const int q_blk = blockIdx.x * kFaBr;
    const int h = blockIdx.y;
    const int W = heads * kFaHd;
    const int h_off = h * kFaHd;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint16_t sK[kFaBc][kFaLd];
    __shared__ __align__(16) uint16_t sV[kFaBc][kFaLd];

    // Load this warp's 16x64 Q tile directly into MMA-A registers (0 SMEM for Q).
    uint32_t rq[4][4];
    const int qr0 = q_blk + warp * 16 + g;
    const int qr1 = qr0 + 8;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int c0 = ks * 16 + 2 * t;
        const int c1 = c0 + 8;
        rq[ks][0] = (qr0 < n) ? *reinterpret_cast<const uint32_t*>(q + (size_t) qr0 * W + h_off + c0) : 0u;
        rq[ks][1] = (qr1 < n) ? *reinterpret_cast<const uint32_t*>(q + (size_t) qr1 * W + h_off + c0) : 0u;
        rq[ks][2] = (qr0 < n) ? *reinterpret_cast<const uint32_t*>(q + (size_t) qr0 * W + h_off + c1) : 0u;
        rq[ks][3] = (qr1 < n) ? *reinterpret_cast<const uint32_t*>(q + (size_t) qr1 * W + h_off + c1) : 0u;
    }

    float o[8][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += kFaBc) {
        // Coalesced 16B (8 BF16) loads for K[64][64] and V[64][64]: 512 uint4s / 128 threads = 4 uint4s each.
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 128;
            const int kr = idx8 >> 3, kc = (idx8 & 7) * 8;
            const int gk = k0 + kr;
            const uint4 kv = (gk < n) ? *reinterpret_cast<const uint4*>(k + (size_t) gk * W + h_off + kc)
                                      : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vv = (gk < n) ? *reinterpret_cast<const uint4*>(v + (size_t) gk * W + h_off + kc)
                                      : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sK[kr][kc]) = kv;
            *reinterpret_cast<uint4*>(&sV[kr][kc]) = vv;
        }
        __syncthreads();

        // S[16][64] = Q[16][64] @ K[64][64]^T
        float s[8][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[j * 8 + g][c0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[j * 8 + g][c1]);
                mma_bf16_m16n8k16(s[j], rq[ks], b0, b1);
            }
        }

        // Scale, mask out-of-bounds keys, and find tile row maxima across the 4 lanes t=0..3.
        float tm0 = m0, tm1 = m1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kk0 = k0 + j * 8 + 2 * t;
            const int kk1 = kk0 + 1;
            s[j][0] = (kk0 < n) ? s[j][0] * scale : -INFINITY;
            s[j][1] = (kk1 < n) ? s[j][1] * scale : -INFINITY;
            s[j][2] = (kk0 < n) ? s[j][2] * scale : -INFINITY;
            s[j][3] = (kk1 < n) ? s[j][3] * scale : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(s[j][0], s[j][1]));
            tm1 = fmaxf(tm1, fmaxf(s[j][2], s[j][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float a0 = __expf(m0 - tm0);
        const float a1 = __expf(m1 - tm1);
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            o[d][0] *= a0;
            o[d][1] *= a0;
            o[d][2] *= a1;
            o[d][3] *= a1;
        }
        m0 = tm0;
        m1 = tm1;

        float sl0 = 0.f, sl1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int j0 = 2 * ks, j1 = j0 + 1;
            const float p00 = __expf(s[j0][0] - m0), p01 = __expf(s[j0][1] - m0);
            const float p02 = __expf(s[j0][2] - m1), p03 = __expf(s[j0][3] - m1);
            const float p10 = __expf(s[j1][0] - m0), p11 = __expf(s[j1][1] - m0);
            const float p12 = __expf(s[j1][2] - m1), p13 = __expf(s[j1][3] - m1);
            sl0 += (p00 + p01) + (p10 + p11);
            sl1 += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_bf16x2(p00, p01);
            pa[ks][1] = pack_bf16x2(p02, p03);
            pa[ks][2] = pack_bf16x2(p10, p11);
            pa[ks][3] = pack_bf16x2(p12, p13);
        }
        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 1);
        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 2);
        sl1 += __shfl_xor_sync(0xffffffffu, sl1, 1);
        sl1 += __shfl_xor_sync(0xffffffffu, sl1, 2);
        l0 += sl0;
        l1 += sl1;

        // O[16][64] += P[16][64] @ V[64][64]
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kr0 = ks * 16 + 2 * t;
            const int kr1 = kr0 + 8;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int col = d * 8 + g;
                const uint32_t b0 = (uint32_t) sV[kr0][col] | ((uint32_t) sV[kr0 + 1][col] << 16);
                const uint32_t b1 = (uint32_t) sV[kr1][col] | ((uint32_t) sV[kr1 + 1][col] << 16);
                mma_bf16_m16n8k16(o[d], pa[ks], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    if (qr0 < n) {
#pragma unroll
        for (int d = 0; d < 8; ++d)
            *reinterpret_cast<uint32_t*>(out + (size_t) qr0 * W + h_off + d * 8 + 2 * t) =
                pack_bf16x2(o[d][0] * inv0, o[d][1] * inv0);
    }
    if (qr1 < n) {
#pragma unroll
        for (int d = 0; d < 8; ++d)
            *reinterpret_cast<uint32_t*>(out + (size_t) qr1 * W + h_off + d * 8 + 2 * t) =
                pack_bf16x2(o[d][2] * inv1, o[d][3] * inv1);
    }
}

// Bidirectional FlashAttention-2 for Pixtral (hd == 128): Q in registers, overlapped cp.async K/V, ldmatrix.x4 / trans, 17 KiB SMEM.
constexpr int kFa128Br = 64, kFa128Bc = 32, kFa128Hd = 128, kFa128Ld = 136;
__global__ void __launch_bounds__(128, 2)
flash_attn_hd128_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                        int n, int heads, float scale, uint16_t* __restrict__ out) {
    const int q_blk = blockIdx.x * kFa128Br;
    const int h = blockIdx.y;
    const int W = heads * kFa128Hd;
    const int h_off = h * kFa128Hd;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const float scale_log2e = scale * 1.4426950408889634f;

    __shared__ __align__(16) uint16_t sK[kFa128Bc][kFa128Ld];
    __shared__ __align__(16) uint16_t sV[kFa128Bc][kFa128Ld];

    // Preload warp's Q[16][128] directly into MMA A registers (zero SMEM for Q).
    uint32_t rq[8][4];
    const int qr0 = q_blk + warp * 16 + g;
    const int qr1 = qr0 + 8;
    const uint16_t* qp0 = (qr0 < n) ? (q + (size_t) qr0 * W + h_off) : nullptr;
    const uint16_t* qp1 = (qr1 < n) ? (q + (size_t) qr1 * W + h_off) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * t;
        const int c1 = c0 + 8;
        rq[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c0) : 0u;
        rq[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c0) : 0u;
        rq[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c1) : 0u;
        rq[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c1) : 0u;
    }

    auto load_tile_async = [&](uint16_t (&dst)[kFa128Bc][kFa128Ld], const uint16_t* gbase, int k0) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 128;
            const int kr = idx8 >> 4, kc = (idx8 & 15) * 8;
            const int gk = k0 + kr;
            if (gk < n) {
                cp_async_cg_16(&dst[kr][kc], gbase + (size_t) gk * W + h_off + kc);
            } else {
                *reinterpret_cast<uint4*>(&dst[kr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    const int ldm_k_row = (lane & 7) + ((lane >> 4) * 8);
    const int ldm_k_col = ((lane >> 3) & 1) * 8;
    const int ldm_v_row = lane & 15;
    const int ldm_v_col = (lane >> 4) * 8;

    const int num_tiles = (n + kFa128Bc - 1) / kFa128Bc;
    load_tile_async(sK, k, 0);
    cp_async_wait_all();
    __syncthreads();

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int k0 = tile * kFa128Bc;
        const int tile_len = min(kFa128Bc, n - k0);
        load_tile_async(sV, v, k0);

        float s[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_col = ks * 16 + ldm_k_col;
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                const uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[np * 16 + ldm_k_row][k_col]));
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                mma_bf16_m16n8k16(s[np * 2], rq[ks], b0_0, b1_0);
                mma_bf16_m16n8k16(s[np * 2 + 1], rq[ks], b0_1, b1_1);
            }
        }

        float tm0 = m0, tm1 = m1;
        if (tile_len == kFa128Bc) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j][0] *= scale_log2e;
                s[j][1] *= scale_log2e;
                s[j][2] *= scale_log2e;
                s[j][3] *= scale_log2e;
                tm0 = fmaxf(tm0, fmaxf(s[j][0], s[j][1]));
                tm1 = fmaxf(tm1, fmaxf(s[j][2], s[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * t;
                const int c1 = c0 + 1;
                s[j][0] = (c0 < tile_len) ? s[j][0] * scale_log2e : -INFINITY;
                s[j][1] = (c1 < tile_len) ? s[j][1] * scale_log2e : -INFINITY;
                s[j][2] = (c0 < tile_len) ? s[j][2] * scale_log2e : -INFINITY;
                s[j][3] = (c1 < tile_len) ? s[j][3] * scale_log2e : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(s[j][0], s[j][1]));
                tm1 = fmaxf(tm1, fmaxf(s[j][2], s[j][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float a0 = (m0 == -INFINITY) ? 0.f : exp2f(m0 - tm0);
        const float a1 = (m1 == -INFINITY) ? 0.f : exp2f(m1 - tm1);
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            o[d][0] *= a0;
            o[d][1] *= a0;
            o[d][2] *= a1;
            o[d][3] *= a1;
        }
        m0 = tm0;
        m1 = tm1;

        float sl0 = 0.f, sl1 = 0.f;
        uint32_t pa[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int j0 = 2 * ks, j1 = j0 + 1;
            const float p00 = exp2f(s[j0][0] - m0), p01 = exp2f(s[j0][1] - m0);
            const float p02 = exp2f(s[j0][2] - m1), p03 = exp2f(s[j0][3] - m1);
            const float p10 = exp2f(s[j1][0] - m0), p11 = exp2f(s[j1][1] - m0);
            const float p12 = exp2f(s[j1][2] - m1), p13 = exp2f(s[j1][3] - m1);
            sl0 += (p00 + p01) + (p10 + p11);
            sl1 += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_bf16x2(p00, p01);
            pa[ks][1] = pack_bf16x2(p02, p03);
            pa[ks][2] = pack_bf16x2(p10, p11);
            pa[ks][3] = pack_bf16x2(p12, p13);
        }
        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 1);
        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 2);
        sl1 += __shfl_xor_sync(0xffffffffu, sl1, 1);
        sl1 += __shfl_xor_sync(0xffffffffu, sl1, 2);
        l0 += sl0;
        l1 += sl1;

        cp_async_wait_all();
        __syncthreads();
        if (tile + 1 < num_tiles) load_tile_async(sK, k, (tile + 1) * kFa128Bc);

        // O[16][128] += P[16][32] @ V[32][128] using ldmatrix.x4.trans (zero SMEM bank conflicts).
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int v_row = ks * 16 + ldm_v_row;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[v_row][dp * 16 + ldm_v_col]));
                ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                mma_bf16_m16n8k16(o[dp * 2], pa[ks], vb0_0, vb1_0);
                mma_bf16_m16n8k16(o[dp * 2 + 1], pa[ks], vb0_1, vb1_1);
            }
        }
        if (tile + 1 < num_tiles) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    if (qr0 < n) {
#pragma unroll
        for (int d = 0; d < 16; ++d)
            *reinterpret_cast<uint32_t*>(out + (size_t) qr0 * W + h_off + d * 8 + 2 * t) =
                pack_bf16x2(o[d][0] * inv0, o[d][1] * inv0);
    }
    if (qr1 < n) {
#pragma unroll
        for (int d = 0; d < 16; ++d)
            *reinterpret_cast<uint32_t*>(out + (size_t) qr1 * W + h_off + d * 8 + 2 * t) =
                pack_bf16x2(o[d][2] * inv1, o[d][3] * inv1);
    }
}

__global__ void softmax_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[(size_t) blockIdx.x * n + i] = to_bf16(__expf(row[i] - m) * inv);
}

__global__ void swiglu_kernel(const float* __restrict__ gu, int f, uint16_t* __restrict__ out) {
    const float* row = gu + (size_t) blockIdx.x * 2 * f;
    uint16_t* orow = out + (size_t) blockIdx.x * f;
    if ((f & 3) == 0) {
        const float4* g4 = reinterpret_cast<const float4*>(row);
        const float4* u4 = reinterpret_cast<const float4*>(row + f);
        uint2* o4 = reinterpret_cast<uint2*>(orow);
        const int f4 = f >> 2;
        for (int i = threadIdx.x; i < f4; i += blockDim.x) {
            const float4 g = g4[i], u = u4[i];
            const __nv_bfloat162 a = __floats2bfloat162_rn(
                g.x / (1.f + __expf(-g.x)) * u.x, g.y / (1.f + __expf(-g.y)) * u.y);
            const __nv_bfloat162 b = __floats2bfloat162_rn(
                g.z / (1.f + __expf(-g.z)) * u.z, g.w / (1.f + __expf(-g.w)) * u.w);
            o4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        }
        return;
    }
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        orow[i] = to_bf16(g / (1.f + __expf(-g)) * row[f + i]);
    }
}

__global__ void swiglu_bf16_kernel(const uint16_t* __restrict__ gu, int f, uint16_t* __restrict__ out) {
    const uint16_t* row = gu + (size_t) blockIdx.x * 2 * f;
    uint16_t* orow = out + (size_t) blockIdx.x * f;
    if ((f & 7) == 0) {
        const uint4* g8 = reinterpret_cast<const uint4*>(row);
        const uint4* u8 = reinterpret_cast<const uint4*>(row + f);
        uint4* o8 = reinterpret_cast<uint4*>(orow);
        const int f8 = f >> 3;
        for (int i = threadIdx.x; i < f8; i += blockDim.x) {
            const uint4 gv = g8[i], uv = u8[i];
            auto pair = [](uint32_t gb, uint32_t ub) -> uint32_t {
                const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb));
                const float2 fu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub));
                const __nv_bfloat162 o = __floats2bfloat162_rn(
                    fg.x / (1.f + __expf(-fg.x)) * fu.x, fg.y / (1.f + __expf(-fg.y)) * fu.y);
                return *reinterpret_cast<const uint32_t*>(&o);
            };
            o8[i] = make_uint4(pair(gv.x, uv.x), pair(gv.y, uv.y), pair(gv.z, uv.z), pair(gv.w, uv.w));
        }
        return;
    }
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row + i));
        const float u = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row + f + i));
        orow[i] = to_bf16(g / (1.f + __expf(-g)) * u);
    }
}

__global__ void unfold2_kernel(const uint16_t* x, int gx, int w, uint16_t* out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[(size_t) mr * 4 * w + i] = x[((size_t) (2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__global__ void gelu_kernel(const float* x, int64_t count, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_bf16(0.5f * v * (1.f + t));
    }
}

__device__ __forceinline__ uint16_t to_f16(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem, const void* gmem, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem), "r"(ok ? 16 : 0) : "memory");
#else
    *reinterpret_cast<uint4*>(smem) = ok ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__global__ void bf16_peak_kernel(const uint16_t* __restrict__ w, uint64_t count, uint32_t* __restrict__ peak_out) {
    uint32_t mx = 0;
    const uint64_t n8 = count >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    auto max_u32 = [](uint32_t p) -> uint32_t {
        return max(p & 0x7fffu, (p >> 16) & 0x7fffu);
    };
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 v = w8[i];
        mx = max(mx, max(max(max_u32(v.x), max_u32(v.y)), max(max_u32(v.z), max_u32(v.w))));
    }
    for (uint64_t i = (n8 << 3) + (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (uint64_t) gridDim.x * blockDim.x) {
        mx = max(mx, (uint32_t) (w[i] & 0x7fffu));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0 && mx > 0) atomicMax(peak_out, mx);
}

__global__ void bf16_to_f16_scale_kernel(uint16_t* __restrict__ w, uint64_t count, float up) {
    const uint64_t n8 = count >> 3;
    uint4* w8 = reinterpret_cast<uint4*>(w);
    auto cvt_pair = [up](uint32_t p) -> uint32_t {
        const float a = __uint_as_float((p & 0xffffu) << 16) * up;
        const float b = __uint_as_float(p & 0xffff0000u) * up;
        return pack_f16x2(a, b);
    };
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 v = w8[i];
        w8[i] = make_uint4(cvt_pair(v.x), cvt_pair(v.y), cvt_pair(v.z), cvt_pair(v.w));
    }
    for (uint64_t i = (n8 << 3) + (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (uint64_t) gridDim.x * blockDim.x) {
        const float a = __uint_as_float((uint32_t) w[i] << 16) * up;
        w[i] = to_f16(a);
    }
}

__global__ void rms_f16_scaled_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                                      float scale, uint16_t* __restrict__ out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    uint16_t* orow = out + (size_t) blockIdx.x * n;
    float ss = 0.f;
    if ((n & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        uint2* o4 = reinterpret_cast<uint2*>(orow);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps) * scale;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i], wt = w4[i];
            o4[i] = make_uint2(pack_f16x2(v.x * inv * wt.x, v.y * inv * wt.y),
                               pack_f16x2(v.z * inv * wt.z, v.w * inv * wt.w));
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps) * scale;
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = to_f16(xr[i] * inv * w[i]);
}

__global__ void rms_f16_from_f16_kernel(const uint16_t* __restrict__ x, const float* __restrict__ w, int n, float eps,
                                        uint16_t* __restrict__ out) {
    __shared__ float red[32];
    const uint16_t* xr = x + (size_t) blockIdx.x * n;
    uint16_t* orow = out + (size_t) blockIdx.x * n;
    float ss = 0.f;
    if ((n & 7) == 0) {
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        uint4* o8 = reinterpret_cast<uint4*>(orow);
        const int n8 = n >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 v = x8[i];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            ss += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y + c.x * c.x + c.y * c.y + d.x * d.x + d.y * d.y;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 v = x8[i];
            const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            o8[i] = make_uint4(pack_f16x2(a.x * inv * wa.x, a.y * inv * wa.y),
                               pack_f16x2(b.x * inv * wa.z, b.y * inv * wa.w),
                               pack_f16x2(c.x * inv * wb.x, c.y * inv * wb.y),
                               pack_f16x2(d.x * inv * wb.z, d.y * inv * wb.w));
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__ushort_as_half(xr[i]));
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__ushort_as_half(xr[i]));
        orow[i] = to_f16(v * inv * w[i]);
    }
}

// Single-launch head-major [heads][rows][hd] Q/K/V split + 2D RoPE on FP16 inputs (STACK:0, 1 sincosf per row/pair).
__global__ void qkv_rope_f16_kernel(const uint16_t* __restrict__ qkv, int rows, int gx, int heads, int hd,
                                    float neg2_log2_theta_over_hd, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                                    uint16_t* __restrict__ v) {
    const int r = blockIdx.x;
    const int pairs = hd >> 1;
    const int width = heads * pairs;
    const __half2* src = reinterpret_cast<const __half2*>(qkv) + (size_t) r * 3 * width;
    __half2* q2 = reinterpret_cast<__half2*>(q);
    __half2* k2 = reinterpret_cast<__half2*>(k);
    __half2* v2 = reinterpret_cast<__half2*>(v);
    const float y = (float) (r / gx), x = (float) (r % gx);
    __shared__ float s_sin[128];
    __shared__ float s_cos[128];
    const int qtr = pairs >> 1;
    if (pairs <= 128) {
        for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
            const int m = i < qtr ? 2 * i : 2 * (i - qtr) + 1;
            const float f = exp2f((float) m * neg2_log2_theta_over_hd);
            sincosf((i < qtr ? y : x) * f, &s_sin[i], &s_cos[i]);
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int h = j / pairs;
        const int i = j - h * pairs;
        float sn, cs;
        if (pairs <= 128) {
            sn = s_sin[i];
            cs = s_cos[i];
        } else {
            const int m = i < qtr ? 2 * i : 2 * (i - qtr) + 1;
            const float f = exp2f((float) m * neg2_log2_theta_over_hd);
            sincosf((i < qtr ? y : x) * f, &sn, &cs);
        }
        const float2 a = __half22float2(src[j]);
        const float2 b = __half22float2(src[width + j]);
        const __half2 c = src[2 * width + j];
        const size_t at = ((size_t) h * rows + r) * pairs + i;
        q2[at] = __floats2half2_rn(a.x * cs - a.y * sn, a.x * sn + a.y * cs);
        k2[at] = __floats2half2_rn(b.x * cs - b.y * sn, b.x * sn + b.y * cs);
        v2[at] = c;
    }
}

// Head-major bidirectional FP16 FlashAttention-2 with Q in registers, overlapped cp.async K/V, ldmatrix.x4 / trans.
template<int HD, int BQ, int BK, int NWARPS, int MIN_CTA>
__global__ void __launch_bounds__(NWARPS * 32, MIN_CTA)
flash_attn_f16_hm_kernel(const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
                         __half* __restrict__ O, int n, int heads, float scale_log2) {
    constexpr int DS = HD + 8;
    constexpr int KS = HD / 16, NT = HD / 8, CH = HD / 8;
    constexpr int NT_K = BK / 8, KT_V = BK / 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const int h = blockIdx.y;
    const int q0 = blockIdx.x * BQ;
    const int OW = heads * HD;
    const __half* Qh = Q + (size_t) h * n * HD;
    const __half* Kh = K + (size_t) h * n * HD;
    const __half* Vh = V + (size_t) h * n * HD;

    __shared__ __align__(16) __half sK[BK * DS];
    __shared__ __align__(16) __half sV[BK * DS];

    uint32_t qa[KS][4];
    const int qr0 = q0 + warp * 16 + gq;
    const int qr1 = qr0 + 8;
    const __half* qp0 = (qr0 < n) ? (Qh + (size_t) qr0 * HD) : nullptr;
    const __half* qp1 = (qr1 < n) ? (Qh + (size_t) qr1 * HD) : nullptr;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        const int c0 = kk * 16 + tg * 2, c1 = c0 + 8;
        qa[kk][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c0) : 0u;
        qa[kk][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c0) : 0u;
        qa[kk][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + c1) : 0u;
        qa[kk][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + c1) : 0u;
    }

    auto stage = [&](__half* dst, const __half* src, int first) {
#pragma unroll
        for (int i = tid; i < BK * CH; i += NWARPS * 32) {
            const int row = i / CH, col = (i % CH) * 8;
            const bool ok = first + row < n;
            const __half* from = ok ? src + (size_t) (first + row) * HD + col : src;
            cp_async_cg_16_pred(dst + row * DS + col, from, ok);
        }
        cp_async_commit();
    };

    const int ldm_k_row = (lane & 7) + ((lane >> 4) * 8);
    const int ldm_k_col = ((lane >> 3) & 1) * 8;
    const int ldm_v_row = lane & 15;
    const int ldm_v_col = (lane >> 4) * 8;

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    stage(sK, Kh, 0);
    for (int k0 = 0; k0 < n; k0 += BK) {
        cp_async_wait_all();
        __syncthreads();
        stage(sV, Vh, k0);

        float s[NT_K][4];
#pragma unroll
        for (int i = 0; i < NT_K; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int col = kk * 16 + ldm_k_col;
#pragma unroll
            for (int nt = 0; nt < NT_K; nt += 2) {
                uint32_t b0, b1, b2, b3;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sK[(nt * 8 + ldm_k_row) * DS + col]);
                ldmatrix_x4(b0, b1, b2, b3, addr);
                mma_f16_m16n8k16(s[nt], qa[kk], b0, b1);
                mma_f16_m16n8k16(s[nt + 1], qa[kk], b2, b3);
            }
        }

        cp_async_wait_all();
        __syncthreads();
        if (k0 + BK < n) stage(sK, Kh, k0 + BK);

        float mx0 = -INFINITY, mx1 = -INFINITY;
        const int tlen = min(BK, n - k0);
        if (tlen == BK) {
#pragma unroll
            for (int nt = 0; nt < NT_K; ++nt) {
                s[nt][0] *= scale_log2;
                s[nt][1] *= scale_log2;
                s[nt][2] *= scale_log2;
                s[nt][3] *= scale_log2;
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < NT_K; ++nt) {
                const int c0 = nt * 8 + tg * 2, c1 = c0 + 1;
                s[nt][0] = c0 < tlen ? s[nt][0] * scale_log2 : -INFINITY;
                s[nt][1] = c1 < tlen ? s[nt][1] * scale_log2 : -INFINITY;
                s[nt][2] = c0 < tlen ? s[nt][2] * scale_log2 : -INFINITY;
                s[nt][3] = c1 < tlen ? s[nt][3] * scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (m0 == -INFINITY) ? 0.f : (mn0 == m0 ? 1.f : exp2f(m0 - mn0));
        const float al1 = (m1 == -INFINITY) ? 0.f : (mn1 == m1 ? 1.f : exp2f(m1 - mn1));
        m0 = mn0;
        m1 = mn1;

        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < NT_K; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
        if (al0 != 1.f || al1 != 1.f) {
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][0] *= al0;
                o[dt][1] *= al0;
                o[dt][2] *= al1;
                o[dt][3] *= al1;
            }
        }
#pragma unroll
        for (int kt = 0; kt < KT_V; ++kt) {
            uint32_t a[4];
            a[0] = pack_f16x2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_f16x2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_f16x2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_f16x2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                uint32_t b0, b1, b2, b3;
                const uint32_t addr =
                    (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + ldm_v_row) * DS + dt * 8 + ldm_v_col]);
                ldmatrix_x4_trans(b0, b1, b2, b3, addr);
                mma_f16_m16n8k16(o[dt], a, b0, b1);
                mma_f16_m16n8k16(o[dt + 1], a, b2, b3);
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    if (qr0 < n) {
#pragma unroll
        for (int dt = 0; dt < NT; ++dt)
            *reinterpret_cast<uint32_t*>(O + (size_t) qr0 * OW + h * HD + dt * 8 + tg * 2) =
                pack_f16x2(o[dt][0] * i0, o[dt][1] * i0);
    }
    if (qr1 < n) {
#pragma unroll
        for (int dt = 0; dt < NT; ++dt)
            *reinterpret_cast<uint32_t*>(O + (size_t) qr1 * OW + h * HD + dt * 8 + tg * 2) =
                pack_f16x2(o[dt][2] * i1, o[dt][3] * i1);
    }
}

__global__ void swiglu_f16_kernel(const uint16_t* __restrict__ gu, int f, float in_scale, float out_scale,
                                  uint16_t* __restrict__ out) {
    const uint16_t* row = gu + (size_t) blockIdx.x * 2 * f;
    uint16_t* orow = out + (size_t) blockIdx.x * f;
    const float comb = in_scale * out_scale;
    if ((f & 7) == 0) {
        const uint4* g8 = reinterpret_cast<const uint4*>(row);
        const uint4* u8 = reinterpret_cast<const uint4*>(row + f);
        uint4* o8 = reinterpret_cast<uint4*>(orow);
        const int f8 = f >> 3;
        for (int i = threadIdx.x; i < f8; i += blockDim.x) {
            const uint4 gv = g8[i], uv = u8[i];
            auto pair = [in_scale, comb](uint32_t gb, uint32_t ub) -> uint32_t {
                const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(&gb));
                const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&ub));
                const float g0 = fg.x * in_scale, g1 = fg.y * in_scale;
                return pack_f16x2((g0 / (1.f + __expf(-g0))) * (fu.x * comb),
                                  (g1 / (1.f + __expf(-g1))) * (fu.y * comb));
            };
            o8[i] = make_uint4(pair(gv.x, uv.x), pair(gv.y, uv.y), pair(gv.z, uv.z), pair(gv.w, uv.w));
        }
        return;
    }
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = __half2float(__ushort_as_half(row[i])) * in_scale;
        const float u = __half2float(__ushort_as_half(row[f + i])) * comb;
        orow[i] = to_f16((g / (1.f + __expf(-g))) * u);
    }
}

__global__ void gelu_f16_kernel(const float* __restrict__ x, int64_t count, uint16_t* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_f16(0.5f * v * (1.f + t));
    }
}

__global__ void softmax_f16_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[(size_t) blockIdx.x * n + i] = to_f16(__expf(row[i] - m) * inv);
}

}  // namespace

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_preprocess_patches(const uint8_t* rgb, int src_w, int src_h, int gx, int gy, int patch, float* horiz, float* out,
                          void* stream) {
    const int dst_w = gx * patch, dst_h = gy * patch;
    if (src_w == dst_w && src_h == dst_h) {
        rgb_identity_patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(rgb, gx, gy, patch, out);
        check("v_preprocess_patches");
        return;
    }
    const dim3 block(16, 16);
    const dim3 grid((unsigned) ((dst_w + 15) / 16), (unsigned) ((src_h + 15) / 16));
    bicubic_horiz_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(rgb, src_w, src_h, dst_w, horiz);
    bicubic_vert_patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(horiz, src_h, gx, gy, patch, out);
    check("v_preprocess_patches");
}

void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_bf16");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream) {
    qkv_rope_kernel_t<float><<<dim3(rows, 3), kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, theta, q, k, v);
    check("v_qkv_rope");
}

void v_qkv_rope_bf16(const uint16_t* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k,
                     uint16_t* v, void* stream) {
    qkv_rope_kernel_t<uint16_t><<<dim3(rows, 3), kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, theta, q, k, v);
    check("v_qkv_rope_bf16");
}

void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream) {
    softmax_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(s, n, p);
    check("v_softmax_bf16");
}

void v_softmax_f16(const float* s, int64_t rows, int n, uint16_t* p, void* stream) {
    softmax_f16_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(s, n, p);
    check("v_softmax_f16");
}

void v_flash_attn_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, int hd, float scale,
                       uint16_t* out, void* stream) {
    if (n <= 0 || heads <= 0) return;
    if (hd == kFaHd) {
        const dim3 grid((unsigned) ((n + kFaBr - 1) / kFaBr), (unsigned) heads);
        flash_attn_hd64_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, k, v, n, heads, scale, out);
    } else if (hd == kFa128Hd) {
        const dim3 grid((unsigned) ((n + kFa128Br - 1) / kFa128Br), (unsigned) heads);
        flash_attn_hd128_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, k, v, n, heads, scale, out);
    } else {
        basalt::throw_runtime("mistral5 v_flash_attn_bf16: only hd == 64 or 128 is supported");
    }
    check("v_flash_attn_bf16");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu");
}

void v_swiglu_bf16(const uint16_t* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu_bf16");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, w, out);
    check("v_unfold2");
}

void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_bf16");
}

bool v_stage_bf16_to_f16(uint16_t* w, uint64_t count, float& scale, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    uint32_t* d_peak = nullptr;
    if (cudaMalloc(&d_peak, sizeof(uint32_t)) != cudaSuccess) return false;
    bool ok = cudaMemsetAsync(d_peak, 0, sizeof(uint32_t), s) == cudaSuccess;
    if (ok && count > 0) {
        const unsigned grid = (unsigned) std::min<uint64_t>(((count >> 3) + kThreads - 1) / kThreads + 1, 512);
        bf16_peak_kernel<<<grid, kThreads, 0, s>>>(w, count, d_peak);
        ok = cudaGetLastError() == cudaSuccess;
    }
    uint32_t peak = 0;
    if (ok) ok = cudaMemcpyAsync(&peak, d_peak, sizeof(uint32_t), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
    cudaFree(d_peak);
    if (!ok || peak >= 0x7f80u) return false;
    const int shift = std::min(24, 15 - ((int) (peak >> 7) - 127));
    scale = std::ldexp(1.f, -shift);
    const float up = std::ldexp(1.f, shift);
    if (count > 0) {
        const unsigned grid = (unsigned) std::min<uint64_t>(((count >> 3) + kThreads - 1) / kThreads + 1, 1024);
        bf16_to_f16_scale_kernel<<<grid, kThreads, 0, s>>>(w, count, up);
        check("v_stage_bf16_to_f16");
    }
    return true;
}

void v_rms_f16_scaled(const float* x, const float* w, int rows, int n, float eps, float scale, uint16_t* out, void* stream) {
    rms_f16_scaled_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, scale, out);
    check("v_rms_f16_scaled");
}

void v_rms_f16_from_f16(const uint16_t* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_f16_from_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_f16_from_f16");
}

void v_qkv_rope_f16(const uint16_t* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k,
                    uint16_t* v, void* stream) {
    const float c = (float) (-2.0 * std::log2((double) theta) / (double) hd);
    qkv_rope_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(qkv, rows, gx, heads, hd, c, q, k, v);
    check("v_qkv_rope_f16");
}

void v_flash_attn_f16(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, int hd, float scale,
                      uint16_t* out, void* stream) {
    if (n <= 0 || heads <= 0) return;
    const float scale_log2 = scale * 1.4426950408889634f;
    if (hd == 128) {
        const dim3 grid((unsigned) ((n + 127) / 128), (unsigned) heads);
        flash_attn_f16_hm_kernel<128, 128, 64, 8, 1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            (const __half*) q, (const __half*) k, (const __half*) v, (__half*) out, n, heads, scale_log2);
    } else if (hd == 64) {
        const dim3 grid((unsigned) ((n + 63) / 64), (unsigned) heads);
        flash_attn_f16_hm_kernel<64, 64, 64, 4, 2><<<grid, 128, 0, (cudaStream_t) stream>>>(
            (const __half*) q, (const __half*) k, (const __half*) v, (__half*) out, n, heads, scale_log2);
    } else {
        basalt::throw_runtime("mistral5 v_flash_attn_f16: only hd == 64 or 128 is supported");
    }
    check("v_flash_attn_f16");
}

void v_swiglu_f16(const uint16_t* gu, int rows, int f, float in_scale, float out_scale, uint16_t* out, void* stream) {
    swiglu_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, in_scale, out_scale, out);
    check("v_swiglu_f16");
}

void v_gelu_f16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_f16_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_f16");
}

}  // namespace basalt::models::mistral5
