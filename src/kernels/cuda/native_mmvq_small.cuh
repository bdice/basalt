// src/kernels/cuda/native_mmvq_small.cuh - the Q4_0, Q5_0, Q8_0 and IQ4_NL kernels of native_mmvq.cu, with the Q8_0
// head and segment kernels.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cuda_pipeline.h>

#include "native_mmvq_single.cuh"

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

// Q8_0 weight words and scales, plain or (Stream) cache-streaming; the same values either way.
template<bool Stream> __device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    if constexpr (Stream) {
        const auto* x = reinterpret_cast<const unsigned short*>(qs);
        int value = __ldcs(x + 2 * i32);
        value |= __ldcs(x + 2 * i32 + 1) << 16;
        return value;
    } else {
        return load_int_b2(qs, i32);
    }
}
template<bool Stream> __device__ __forceinline__ float q80_scale(const Q80Block* b) {
    if constexpr (Stream) return __half2float(__ldcs(&b->d));
    else return b->d;
}
template<bool Stream> __device__ __forceinline__ float small_q8_dot_s(const Q80Block* __restrict__ w,
                                                                    const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = q80_word<Stream>(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = q80_scale<Stream>(w);
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = DP4A(v.x, q8[i], sumi);
        sumi = DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// Bit-exact 1-warp-per-row Q4_0 multi-column kernel for ncols 5..8 on SM121: preserves the exact 4-chain
// (stride-64 block) FP32 accumulation order of native_mmvq_multi_kernel (bitdiff=0, 100% width-invariant across T=1..8)
// while eliminating cross-warp shared memory, __syncthreads(), and idle-warp tail iterations.
template <int NCOLS>
__launch_bounds__(128, 3)
__global__ void native_q40_warp1r_exact_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out) {
    pdl_launch_dependents();
    pdl_wait();
    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / 32;
    const int iqs = 2 * (lane & 1);
    const Q40Block* wr = w + std::size_t(row) * blocks_per_row;
    float c0[NCOLS] = {}, c1[NCOLS] = {}, c2[NCOLS] = {}, c3[NCOLS] = {};
    auto accum = [&](int kbx, float (&c)[NCOLS]) {
        const float d = wr[kbx].d;
        const int va = load_int_b2(wr[kbx].qs, iqs), vb = load_int_b2(wr[kbx].qs, iqs + 1);
        const int lo0 = va & 0x0f0f0f0f, hi0 = (va >> 4) & 0x0f0f0f0f;
        const int lo1 = vb & 0x0f0f0f0f, hi1 = (vb >> 4) & 0x0f0f0f0f;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * blocks_per_row + kbx;
            const int* q8 = reinterpret_cast<const int*>(xb->qs);
            const int x0 = __ldg(q8 + iqs), x1 = __ldg(q8 + iqs + 1);
            const int x4 = __ldg(q8 + iqs + 4), x5 = __ldg(q8 + iqs + 5);
            const float2 ds = __half22float2(__ldg(&xb->ds));
            int s = 0;
            s = DP4A(lo0, x0, s); s = DP4A(hi0, x4, s);
            s = DP4A(lo1, x1, s); s = DP4A(hi1, x5, s);
            c[j] += d * (s * ds.x - 4.0f * ds.y);
        }
    };
    const int k0 = lane >> 1;
    for (int base = 0; base < blocks_per_row; base += 64) {
        if (base + k0 < blocks_per_row) accum(base + k0, c0);
        if (base + 16 + k0 < blocks_per_row) accum(base + 16 + k0, c1);
        if (base + 32 + k0 < blocks_per_row) accum(base + 32 + k0, c2);
        if (base + 48 + k0 < blocks_per_row) accum(base + 48 + k0, c3);
    }
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const float s = warp_sum(((c0[j] + c1[j]) + c2[j]) + c3[j]);
        if (lane == 0) y[std::size_t(j) * n_out + row] = s;
    }
}

// Bit-exact 1-warp-per-row Q4_0 full-K TMA kernel on SM121 for K <= 4096 (K % 512 == 0, n_out % 4 == 0, 16B-aligned W):
// stages all 4 * row_bytes (<= 9,216 B) via ONE tid==0 TMA 1D bulk load (L2::evict_first) before pdl_wait(), reads
// L1/L2-resident Q8_1 activations via __ldg (no sx SMEM), and replays the exact 4-chain (stride-64 block) FP32
// accumulation order sequentially per chain to keep register usage low and STACK:0 across NCOLS=1..8.
template <int NCOLS>
__launch_bounds__(128, 4)
__global__ void native_q40_tma_fullk_exact_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                  float* __restrict__ y, int n_in, int n_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ uint4 smem_u4[];
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_u4);
    __shared__ alignas(8) uint64_t mbar;

    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int row0 = int(blockIdx.x) * 4;
    const int row = row0 + warp;
    const int blocks_per_row = n_in / 32;
    const int row_bytes = blocks_per_row * 18;
    const int tx_bytes = 4 * row_bytes;

    pdl_launch_dependents();
    if (tid == 0) {
        const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
        const unsigned sw_a = (unsigned) __cvta_generic_to_shared(sw);
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(w + std::size_t(row0) * blocks_per_row);
        uint64_t pol;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                     ::"r"(mb), "r"(tx_bytes) : "memory");
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
            ::"r"(sw_a), "l"(w_src), "r"(tx_bytes), "r"(mb), "l"(pol) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mb) : "memory");
    }
    pdl_wait();
    if (tid == 0) {
        const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
        asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0, %1;\n"
                     "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                     ::"r"(mb), "r"(0x989680u) : "memory");
    }
    __syncthreads();

    const int iqs = 2 * (lane & 1);
    const int k0 = lane >> 1;
    const Q40Block* wr = reinterpret_cast<const Q40Block*>(sw + warp * row_bytes);

    float total[NCOLS] = {};
#pragma unroll 1
    for (int chain = 0; chain < 4; ++chain) {
        float c[NCOLS] = {};
        for (int kbx = chain * 16 + k0; kbx < blocks_per_row; kbx += 64) {
            const float d = wr[kbx].d;
            const int va = load_int_b2(wr[kbx].qs, iqs), vb = load_int_b2(wr[kbx].qs, iqs + 1);
            const int lo0 = va & 0x0f0f0f0f, hi0 = (va >> 4) & 0x0f0f0f0f;
            const int lo1 = vb & 0x0f0f0f0f, hi1 = (vb >> 4) & 0x0f0f0f0f;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * blocks_per_row + kbx;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                const int x0 = __ldg(q8 + iqs), x1 = __ldg(q8 + iqs + 1);
                const int x4 = __ldg(q8 + iqs + 4), x5 = __ldg(q8 + iqs + 5);
                const float2 ds = __half22float2(__ldg(&xb->ds));
                int s = 0;
                s = DP4A(lo0, x0, s); s = DP4A(hi0, x4, s);
                s = DP4A(lo1, x1, s); s = DP4A(hi1, x5, s);
                c[j] += d * (s * ds.x - 4.0f * ds.y);
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            total[j] = (chain == 0) ? c[j] : (total[j] + c[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const float s = warp_sum(total[j]);
        if (lane == 0) y[std::size_t(j) * n_out + row] = s;
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out;
    __trap();
#endif
}

// Multi-slab bit-exact Q4_0 full-K TMA kernel for ncols > 8: stages 4 * row_bytes once via TMA (L2::evict_first)
// and reuses the shared-memory weights across 8-column slabs, avoiding repeated DRAM trunk reads at R = 9..32.
__launch_bounds__(128, 4)
__global__ void native_q40_tma_fullk_slab_exact_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ uint4 smem_u4[];
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_u4);
    __shared__ alignas(8) uint64_t mbar;

    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int row0 = int(blockIdx.x) * 4;
    const int row = row0 + warp;
    const int blocks_per_row = n_in / 32;
    const int row_bytes = blocks_per_row * 18;
    const int tx_bytes = 4 * row_bytes;

    pdl_launch_dependents();
    if (tid == 0) {
        const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
        const unsigned sw_a = (unsigned) __cvta_generic_to_shared(sw);
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(w + std::size_t(row0) * blocks_per_row);
        uint64_t pol;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                     ::"r"(mb), "r"(tx_bytes) : "memory");
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
            ::"r"(sw_a), "l"(w_src), "r"(tx_bytes), "r"(mb), "l"(pol) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mb) : "memory");
    }
    pdl_wait();
    if (tid == 0) {
        const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
        asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0, %1;\n"
                     "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                     ::"r"(mb), "r"(0x989680u) : "memory");
    }
    __syncthreads();

    const int iqs = 2 * (lane & 1);
    const int k0 = lane >> 1;
    const Q40Block* wr = reinterpret_cast<const Q40Block*>(sw + warp * row_bytes);

    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int rem = ncols - c0 < 8 ? ncols - c0 : 8;
        const Q81Block* x_slab = x + std::size_t(c0) * blocks_per_row;
        float* y_slab = y + std::size_t(c0) * n_out;
        float total[8] = {};
#pragma unroll 1
        for (int chain = 0; chain < 4; ++chain) {
            float c[8] = {};
            for (int kbx = chain * 16 + k0; kbx < blocks_per_row; kbx += 64) {
                const float d = wr[kbx].d;
                const int va = load_int_b2(wr[kbx].qs, iqs), vb = load_int_b2(wr[kbx].qs, iqs + 1);
                const int lo0 = va & 0x0f0f0f0f, hi0 = (va >> 4) & 0x0f0f0f0f;
                const int lo1 = vb & 0x0f0f0f0f, hi1 = (vb >> 4) & 0x0f0f0f0f;
                if (rem == 8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const Q81Block* xb = x_slab + std::size_t(j) * blocks_per_row + kbx;
                        const int* q8 = reinterpret_cast<const int*>(xb->qs);
                        const int x0 = __ldg(q8 + iqs), x1 = __ldg(q8 + iqs + 1);
                        const int x4 = __ldg(q8 + iqs + 4), x5 = __ldg(q8 + iqs + 5);
                        const float2 ds = __half22float2(__ldg(&xb->ds));
                        int s = 0;
                        s = DP4A(lo0, x0, s); s = DP4A(hi0, x4, s);
                        s = DP4A(lo1, x1, s); s = DP4A(hi1, x5, s);
                        c[j] += d * (s * ds.x - 4.0f * ds.y);
                    }
                } else {
                    for (int j = 0; j < rem; ++j) {
                        const Q81Block* xb = x_slab + std::size_t(j) * blocks_per_row + kbx;
                        const int* q8 = reinterpret_cast<const int*>(xb->qs);
                        const int x0 = __ldg(q8 + iqs), x1 = __ldg(q8 + iqs + 1);
                        const int x4 = __ldg(q8 + iqs + 4), x5 = __ldg(q8 + iqs + 5);
                        const float2 ds = __half22float2(__ldg(&xb->ds));
                        int s = 0;
                        s = DP4A(lo0, x0, s); s = DP4A(hi0, x4, s);
                        s = DP4A(lo1, x1, s); s = DP4A(hi1, x5, s);
                        c[j] += d * (s * ds.x - 4.0f * ds.y);
                    }
                }
            }
            for (int j = 0; j < rem; ++j) total[j] = (chain == 0) ? c[j] : (total[j] + c[j]);
        }
        for (int j = 0; j < rem; ++j) {
            const float s = warp_sum(total[j]);
            if (lane == 0) y_slab[std::size_t(j) * n_out + row] = s;
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

// SM89+/SM121 INT8 Tensor Core (mma.m16n8k32.s32.s8.s8.s32) Q4_0 x Q8_1 GEMM for ncols in 9..32 (n_in > 4096).
// 128 threads (4 warps: 2 on M=32 rows x 2 on K), 2-stage cp.async (K_TILE=8 blocks = 256 elems, 4608B W/stage).
// Exact integer dot product per Q4_0 block (no weight re-packing, 0 extra VRAM, ~2x faster than scalar dp4a slabs).
template <int NSLABS>
__launch_bounds__(128, 4)
__global__ void native_q40_imma_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kTileBlocks = 8;                    // 256 elements per stage
    constexpr int kTileRows = 32;                     // 2 M-warps x 16 rows
    constexpr int kWBytes = kTileRows * kTileBlocks * 18;      // 4608 B (multiple of 16)
    constexpr int kXCols = NSLABS * 8;
    constexpr int kXBytes = kXCols * kTileBlocks * 36;         // 2304 * NSLABS B (multiple of 16)
    constexpr int kStageBytes = kWBytes + kXBytes;
    extern __shared__ uint8_t smem_raw[];

    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int wm = warp & 1;                          // 0..1 (16 rows each)
    const int wk = warp >> 1;                         // 0..1 (4 blocks each per 8-block tile)
    const int gid = lane >> 2;                        // 0..7
    const int tid4 = lane & 3;                        // 0..3
    const int row0 = int(blockIdx.x) * kTileRows;
    const int blocks_per_row = n_in >> 5;
    const int n_tiles = blocks_per_row / kTileBlocks;

    auto stage_w = [&](int stg) -> uint8_t* { return smem_raw + stg * kStageBytes; };
    auto stage_x = [&](int stg) -> uint8_t* { return smem_raw + stg * kStageBytes + kWBytes; };

    auto issue_tile = [&](int stg, int t) {
        const int b0 = t * kTileBlocks;
        uint8_t* sw = stage_w(stg);
        // 32 rows * 144 B = 4608 B = 288 x 16B vectors; row r has 9 x 16B vectors.
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w + std::size_t(row0) * blocks_per_row + b0);
        const std::size_t w_stride = std::size_t(blocks_per_row) * 18u;
        for (int v = tid; v < 288; v += 128) {
            const int rr = v / 9;
            const int cc = v - rr * 9;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(sw + v * 16));
            const uint8_t* src = w_base + std::size_t(rr) * w_stride + cc * 16;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
        }
        uint8_t* sx = stage_x(stg);
        // kXCols * 288 B = kXCols * 18 x 16B vectors.
        const int x_vecs = kXCols * 18;
        for (int v = tid; v < x_vecs; v += 128) {
            const int col = v / 18;
            const int cc = v - col * 18;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(sx + v * 16));
            const bool valid = col < ncols;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(x + std::size_t(valid ? col : 0) * blocks_per_row + b0) + cc * 16;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    pdl_launch_dependents();
    pdl_wait();

    issue_tile(0, 0);
    float acc[NSLABS][4];
#pragma unroll
    for (int s = 0; s < NSLABS; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        if (t + 1 < n_tiles) {
            issue_tile(cur ^ 1, t + 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const uint8_t* sw = stage_w(cur);
        const uint8_t* sx = stage_x(cur);
        const int r_lo = wm * 16 + gid;
        const int r_hi = r_lo + 8;
        const Q40Block* wb_lo = reinterpret_cast<const Q40Block*>(sw + r_lo * (kTileBlocks * 18));
        const Q40Block* wb_hi = reinterpret_cast<const Q40Block*>(sw + r_hi * (kTileBlocks * 18));

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int b = wk * 4 + kb;
            const float d_lo = __half2float(wb_lo[b].d);
            const float d_hi = __half2float(wb_hi[b].d);
            const uint32_t va = static_cast<uint32_t>(load_int_b2(wb_lo[b].qs, tid4));
            const uint32_t vb = static_cast<uint32_t>(load_int_b2(wb_hi[b].qs, tid4));
            const uint32_t a0 = va & 0x0f0f0f0fu;
            const uint32_t a2 = (va >> 4) & 0x0f0f0f0fu;
            const uint32_t a1 = vb & 0x0f0f0f0fu;
            const uint32_t a3 = (vb >> 4) & 0x0f0f0f0fu;

#pragma unroll
            for (int s = 0; s < NSLABS; ++s) {
                const Q81Block* xb = reinterpret_cast<const Q81Block*>(sx + (s * 8 + gid) * (kTileBlocks * 36)) + b;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                const uint32_t b0 = static_cast<uint32_t>(q8[tid4]);
                const uint32_t b1 = static_cast<uint32_t>(q8[4 + tid4]);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const Q81Block* x0 = reinterpret_cast<const Q81Block*>(sx + (s * 8 + 2 * tid4) * (kTileBlocks * 36)) + b;
                const Q81Block* x1 = reinterpret_cast<const Q81Block*>(sx + (s * 8 + 2 * tid4 + 1) * (kTileBlocks * 36)) + b;
                const float2 ds0 = __half22float2(x0->ds);
                const float2 ds1 = __half22float2(x1->ds);
                acc[s][0] = fmaf(d_lo, fmaf(float(d0), ds0.x, -8.0f * ds0.y), acc[s][0]);
                acc[s][1] = fmaf(d_lo, fmaf(float(d1), ds1.x, -8.0f * ds1.y), acc[s][1]);
                acc[s][2] = fmaf(d_hi, fmaf(float(d2), ds0.x, -8.0f * ds0.y), acc[s][2]);
                acc[s][3] = fmaf(d_hi, fmaf(float(d3), ds1.x, -8.0f * ds1.y), acc[s][3]);
            }
        }
        if (t + 1 < n_tiles) __syncthreads();
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_raw);
    const int r_lo = wm * 16 + gid;
    const int r_hi = r_lo + 8;
    if (wk == 1) {
#pragma unroll
        for (int s = 0; s < NSLABS; ++s) {
            const int c0 = s * 8 + 2 * tid4;
            red[r_lo * kXCols + c0] = acc[s][0];
            red[r_lo * kXCols + c0 + 1] = acc[s][1];
            red[r_hi * kXCols + c0] = acc[s][2];
            red[r_hi * kXCols + c0 + 1] = acc[s][3];
        }
    }
    __syncthreads();
    if (wk == 0) {
#pragma unroll
        for (int s = 0; s < NSLABS; ++s) {
            const int c0 = s * 8 + 2 * tid4;
            if (c0 < ncols) {
                y[std::size_t(c0) * n_out + row0 + r_lo] = acc[s][0] + red[r_lo * kXCols + c0];
                y[std::size_t(c0) * n_out + row0 + r_hi] = acc[s][2] + red[r_hi * kXCols + c0];
            }
            if (c0 + 1 < ncols) {
                y[std::size_t(c0 + 1) * n_out + row0 + r_lo] = acc[s][1] + red[r_lo * kXCols + c0 + 1];
                y[std::size_t(c0 + 1) * n_out + row0 + r_hi] = acc[s][3] + red[r_hi * kXCols + c0 + 1];
            }
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

// SM90+/SM121 single-TMA-bulk full-K + INT8 Tensor Core (mma.m16n8k32.s32.s8.s8.s32) Q4_0 x Q8_1 GEMM for
// n_in <= 4096 and ncols in 9..64: one hardware TMA bulk transfer (L2::evict_first) loads 16 full rows into SMEM,
// 4 warps split K with zero X-staging overhead (X stays L2-resident). Loops in <=16-col chunks (STACK:0).
template <int NSLABS>
__launch_bounds__(128, 4)
__global__ void native_q40_tma_imma_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                           float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int kTileRows = 16;
    constexpr int kChunkCols = NSLABS * 8;
    extern __shared__ uint4 smem_u4[];
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_u4);
    __shared__ alignas(8) uint64_t mbar;

    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3
    const int row0 = int(blockIdx.x) * kTileRows;
    const int blocks_per_row = n_in >> 5;
    const int row_bytes = blocks_per_row * 18;
    const int tx_bytes = kTileRows * row_bytes;

    pdl_launch_dependents();
    if (tid == 0) {
        const unsigned mb = static_cast<unsigned>(__cvta_generic_to_shared(&mbar));
        const unsigned sw_a = static_cast<unsigned>(__cvta_generic_to_shared(sw));
        const uint8_t* w_src = reinterpret_cast<const uint8_t*>(w + std::size_t(row0) * blocks_per_row);
        uint64_t pol;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(tx_bytes) : "memory");
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
            :: "r"(sw_a), "l"(w_src), "r"(tx_bytes), "r"(mb), "l"(pol) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb) : "memory");
    }
    pdl_wait();
    if (tid == 0) {
        const unsigned mb = static_cast<unsigned>(__cvta_generic_to_shared(&mbar));
        asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0, %1;\n"
                     "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                     :: "r"(mb), "r"(0x989680u) : "memory");
    }
    __syncthreads();

    const Q40Block* wb_lo = reinterpret_cast<const Q40Block*>(sw + gid * row_bytes);
    const Q40Block* wb_hi = reinterpret_cast<const Q40Block*>(sw + (gid + 8) * row_bytes);
    constexpr int kWarpPlane = kTileRows * kChunkCols;
    __shared__ float red[3 * kWarpPlane];

#pragma unroll 1
    for (int c_base = 0; c_base < ncols; c_base += kChunkCols) {
        const int rem = ncols - c_base < kChunkCols ? ncols - c_base : kChunkCols;
        const Q81Block* x_base = x + std::size_t(c_base) * blocks_per_row;
        float* y_base = y + std::size_t(c_base) * n_out;
        float acc[NSLABS][4];
#pragma unroll
        for (int s = 0; s < NSLABS; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;

        for (int b = warp; b < blocks_per_row; b += 4) {
            const float d_lo = __half2float(wb_lo[b].d);
            const float d_hi = __half2float(wb_hi[b].d);
            const uint32_t va = static_cast<uint32_t>(load_int_b2(wb_lo[b].qs, tid4));
            const uint32_t vb = static_cast<uint32_t>(load_int_b2(wb_hi[b].qs, tid4));
            const uint32_t a0 = va & 0x0f0f0f0fu;
            const uint32_t a2 = (va >> 4) & 0x0f0f0f0fu;
            const uint32_t a1 = vb & 0x0f0f0f0fu;
            const uint32_t a3 = (vb >> 4) & 0x0f0f0f0fu;
#pragma unroll
            for (int s = 0; s < NSLABS; ++s) {
                const int cb = s * 8 + gid;
                const Q81Block* xb = x_base + std::size_t(cb < rem ? cb : 0) * blocks_per_row + b;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                const uint32_t b0 = cb < rem ? static_cast<uint32_t>(__ldg(q8 + tid4)) : 0u;
                const uint32_t b1 = cb < rem ? static_cast<uint32_t>(__ldg(q8 + 4 + tid4)) : 0u;
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const int c0 = s * 8 + 2 * tid4;
                const int c1 = c0 + 1;
                const float2 ds0 = c0 < rem ? __half22float2(__ldg(&x_base[std::size_t(c0) * blocks_per_row + b].ds)) : make_float2(0.f, 0.f);
                const float2 ds1 = c1 < rem ? __half22float2(__ldg(&x_base[std::size_t(c1) * blocks_per_row + b].ds)) : make_float2(0.f, 0.f);
                acc[s][0] = fmaf(d_lo, fmaf(float(d0), ds0.x, -8.0f * ds0.y), acc[s][0]);
                acc[s][1] = fmaf(d_lo, fmaf(float(d1), ds1.x, -8.0f * ds1.y), acc[s][1]);
                acc[s][2] = fmaf(d_hi, fmaf(float(d2), ds0.x, -8.0f * ds0.y), acc[s][2]);
                acc[s][3] = fmaf(d_hi, fmaf(float(d3), ds1.x, -8.0f * ds1.y), acc[s][3]);
            }
        }

        if (c_base > 0) __syncthreads();
        if (warp > 0) {
            float* wp = red + (warp - 1) * kWarpPlane;
#pragma unroll
            for (int s = 0; s < NSLABS; ++s) {
                const int c0 = s * 8 + 2 * tid4;
                wp[gid * kChunkCols + c0] = acc[s][0];
                wp[gid * kChunkCols + c0 + 1] = acc[s][1];
                wp[(gid + 8) * kChunkCols + c0] = acc[s][2];
                wp[(gid + 8) * kChunkCols + c0 + 1] = acc[s][3];
            }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int s = 0; s < NSLABS; ++s) {
                const int c0 = s * 8 + 2 * tid4;
                const int o_lo = gid * kChunkCols + c0;
                const int o_hi = (gid + 8) * kChunkCols + c0;
                if (c0 < rem) {
                    y_base[std::size_t(c0) * n_out + row0 + gid] =
                        acc[s][0] + red[o_lo] + red[kWarpPlane + o_lo] + red[2 * kWarpPlane + o_lo];
                    y_base[std::size_t(c0) * n_out + row0 + gid + 8] =
                        acc[s][2] + red[o_hi] + red[kWarpPlane + o_hi] + red[2 * kWarpPlane + o_hi];
                }
                if (c0 + 1 < rem) {
                    y_base[std::size_t(c0 + 1) * n_out + row0 + gid] =
                        acc[s][1] + red[o_lo + 1] + red[kWarpPlane + o_lo + 1] + red[2 * kWarpPlane + o_lo + 1];
                    y_base[std::size_t(c0 + 1) * n_out + row0 + gid + 8] =
                        acc[s][3] + red[o_hi + 1] + red[kWarpPlane + o_hi + 1] + red[2 * kWarpPlane + o_hi + 1];
                }
            }
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
    __trap();
#endif
}

// Bit-exact 1-warp-per-row Q4_0 kernel with double-buffered 32-block (1,024-elem) 16B coalesced cp.async (or TMA 1D
// bulk L2::evict_first when USE_TMA=true) weight + shared Q8_1 activation staging on SM121. Preserves the exact 4-chain
// (stride-64 block) FP32 accumulation order of native_mmvq_multi_kernel (bitdiff=0 across T=1..8) for K % 1024 == 0
// and 16B-aligned buffers.
template <int NCOLS, bool USE_TMA = false>
__launch_bounds__(128, 3)
__global__ void native_q40_staged32_exact_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ uint4 smem_u4[];
    uint8_t* smem = reinterpret_cast<uint8_t*>(smem_u4);
    constexpr int kWBytes = 32 * 18;   // 576 B = 36 x 16B
    constexpr int kXBytes = 32 * 36;   // 1152 B = 72 x 16B
    uint8_t* sw0 = smem;
    uint8_t* sw1 = sw0 + 4 * kWBytes;
    uint8_t* sx0 = sw1 + 4 * kWBytes;
    uint8_t* sx1 = sx0 + NCOLS * kXBytes;

    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;
    const int row = int(blockIdx.x) * 4 + warp;
    const int blocks_per_row = n_in / 32;
    const int iqs = 2 * (lane & 1);
    const int k0 = lane >> 1;

    pdl_launch_dependents();
    // Weights are constant across layers; prefetch tile 0 weights before waiting on producer activations.
    if (row < n_out) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(w + std::size_t(row) * blocks_per_row);
        uint8_t* dst = sw0 + warp * kWBytes;
        __pipeline_memcpy_async(dst + lane * 16, src + lane * 16, 16);
        if (lane < 4) __pipeline_memcpy_async(dst + (lane + 32) * 16, src + (lane + 32) * 16, 16);
    }
    pdl_wait();
    {
        const int tot_x_vecs = NCOLS * 72;
        for (int idx = tid; idx < tot_x_vecs; idx += 128) {
            const int j = idx / 72;
            const int v = idx - j * 72;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(x + std::size_t(j) * blocks_per_row);
            __pipeline_memcpy_async(sx0 + j * kXBytes + v * 16, src + v * 16, 16);
        }
        __pipeline_commit();
    }

    auto issue_tile = [&](int base, uint8_t* sw, uint8_t* sx) {
        if (row < n_out) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(w + std::size_t(row) * blocks_per_row + base);
            uint8_t* dst = sw + warp * kWBytes;
            __pipeline_memcpy_async(dst + lane * 16, src + lane * 16, 16);
            if (lane < 4) __pipeline_memcpy_async(dst + (lane + 32) * 16, src + (lane + 32) * 16, 16);
        }
        const int tot_x_vecs = NCOLS * 72;
        for (int idx = tid; idx < tot_x_vecs; idx += 128) {
            const int j = idx / 72;
            const int v = idx - j * 72;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(x + std::size_t(j) * blocks_per_row + base);
            __pipeline_memcpy_async(sx + j * kXBytes + v * 16, src + v * 16, 16);
        }
        __pipeline_commit();
    };

    float c0[NCOLS] = {}, c1[NCOLS] = {}, c2[NCOLS] = {}, c3[NCOLS] = {};
    const int ntiles = blocks_per_row / 32;

    for (int tile = 0; tile < ntiles; ++tile) {
        const int base = tile * 32;
        uint8_t* sw = (tile & 1) ? sw1 : sw0;
        uint8_t* sx = (tile & 1) ? sx1 : sx0;
        if (tile + 1 < ntiles) {
            issue_tile(base + 32, (tile & 1) ? sw0 : sw1, (tile & 1) ? sx0 : sx1);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        if (row < n_out) {
            const Q40Block* wr = reinterpret_cast<const Q40Block*>(sw + warp * kWBytes);
            auto accum = [&](int local_k, float (&c)[NCOLS]) {
                const float d = wr[local_k].d;
                const int va = load_int_b2(wr[local_k].qs, iqs), vb = load_int_b2(wr[local_k].qs, iqs + 1);
                const int lo0 = va & 0x0f0f0f0f, hi0 = (va >> 4) & 0x0f0f0f0f;
                const int lo1 = vb & 0x0f0f0f0f, hi1 = (vb >> 4) & 0x0f0f0f0f;
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block* xb = reinterpret_cast<const Q81Block*>(sx + j * kXBytes) + local_k;
                    const int* q8 = reinterpret_cast<const int*>(xb->qs);
                    const int x0 = q8[iqs], x1 = q8[iqs + 1];
                    const int x4 = q8[iqs + 4], x5 = q8[iqs + 5];
                    const float2 ds = __half22float2(xb->ds);
                    int s = 0;
                    s = DP4A(lo0, x0, s); s = DP4A(hi0, x4, s);
                    s = DP4A(lo1, x1, s); s = DP4A(hi1, x5, s);
                    c[j] += d * (s * ds.x - 4.0f * ds.y);
                }
            };
            if ((tile & 1) == 0) {
                accum(k0, c0);
                accum(16 + k0, c1);
            } else {
                accum(k0, c2);
                accum(16 + k0, c3);
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float s = warp_sum(((c0[j] + c1[j]) + c2[j]) + c3[j]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = s;
        }
    }
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}


// The Q8_0 one-column kernel: the same per-row arithmetic as native_small_mmvq_kernel, with the first weight blocks
// loaded before pdl_wait (weights are constant) and the dependents let in at the start, so the launch overlaps the
// previous kernel's tail. Plain launches run it unchanged. Stream: the weights are read cache-streaming.
// NCOLS > 1 (not SmallK): columns j read x + j * (n_in / 32) and write y + j * n_out, each weight block loaded once
// for all of them; each column's sums are the one-column kernel's in the same order, so it is BITWISE a one-column
// call on that column, like native_mmvq_multi_kernel's exact layout (which this replaces for Q8_0).
// The body takes the block's index `bx` (blockIdx.x in its own launch; a segment's own index in a segmented launch).
template<bool SmallK, bool Stream, int NCOLS>
__device__ __forceinline__ void small_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out, int bx) {
    static_assert(NCOLS == 1 || !SmallK, "columns take the one-row layout");
    constexpr int Qi = 8;
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    constexpr int NPRE = 3;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / 32;
    const int x_stride = n_in / 32;
    const int kbx0 = tid / (Qi / 2);
    const int kqs = 2 * (tid % (Qi / 2));
    float d0[ROWS][NPRE];
    int v0[ROWS][NPRE], v1[ROWS][NPRE];
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (kbx < blocks_per_row && row0 + i < n_out) {
                const Q80Block* b = w + std::size_t(row0 + i) * blocks_per_row + kbx;
                v0[i][p] = q80_word<Stream>(b->qs, kqs);
                v1[i][p] = q80_word<Stream>(b->qs, kqs + 1);
                d0[i][p] = q80_scale<Stream>(b);
            }
        }
    }
    pdl_launch_dependents();
    pdl_wait();
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                const int* u = reinterpret_cast<const int*>(xj->qs);
                const float d1 = __low2float(xj->ds);
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    if (row0 + i < n_out) {
                        int sumi = 0;
                        sumi = DP4A(v0[i][p], u[kqs], sumi);
                        sumi = DP4A(v1[i][p], u[kqs + 1], sumi);
                        tmp[j][i] += d0[i][p] * d1 * float(sumi);
                    }
                }
            }
        }
    }
    for (int kbx = kbx0 + NPRE * BLOCKS_PER_ITER; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                if constexpr (NCOLS == 1) {
                    tmp[0][i] += small_q8_dot_s<Stream>(w + block, x + kbx, kqs);
                } else {
                    const int a0 = q80_word<Stream>(w[block].qs, kqs), a1 = q80_word<Stream>(w[block].qs, kqs + 1);
                    const float d = q80_scale<Stream>(w + block);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                        const int* u = reinterpret_cast<const int*>(xj->qs);
                        int sumi = 0;
                        sumi = DP4A(a0, u[kqs], sumi);
                        sumi = DP4A(a1, u[kqs + 1], sumi);
                        tmp[j][i] += d * __low2float(xj->ds) * float(sumi);
                    }
                }
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<bool SmallK, bool Stream = false, int NCOLS = 1>
__launch_bounds__(WARPS * WARP, NCOLS > 1 ? 8 : 1)
__global__ void native_small_q80_kernel(const Q80Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    small_q80_body<SmallK, Stream, NCOLS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// A segmented launch: up to three row ranges of one matrix, each with its own input and output, the blocks of segment
// i after those of the segments before it. Each block runs as block (its index - the segment's first) of the segment's
// own launch, so every output is that launch's bits.
struct SegArgs {
    int end[3];               // a segment's last block + 1, cumulative
    int row0[3], n_out[3];    // its first row in the matrix and its rows
    const Q81Block* x[3];
    float* y[3];
};
struct SegPick {
    int bx, row0, n_out;
    const Q81Block* x;
    float* y;
};
__device__ __forceinline__ SegPick seg_pick(const SegArgs& a, int b) {
    const int i = b < a.end[0] ? 0 : b < a.end[1] ? 1 : 2;
    return {b - (i == 0 ? 0 : i == 1 ? a.end[0] : a.end[1]), i == 0 ? a.row0[0] : i == 1 ? a.row0[1] : a.row0[2],
            i == 0 ? a.n_out[0] : i == 1 ? a.n_out[1] : a.n_out[2], i == 0 ? a.x[0] : i == 1 ? a.x[1] : a.x[2],
            i == 0 ? a.y[0] : i == 1 ? a.y[1] : a.y[2]};
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, NCOLS > 1 ? 8 : 1)
__global__ void native_small_q80_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    small_q80_body<false, false, NCOLS>(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, n_in, p.n_out, p.bx);
}

// n_heads block-diagonal products in one launch: head h multiplies its own n_out rows by its own activation row.
// Each head's blocks run as its own native_small_q80_kernel launch would (SmallK included), so every output is that
// call's bits.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_q80_heads_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) {
    const std::size_t blocks = std::size_t(n_in / 32);
    const std::size_t h = std::size_t(blockIdx.y);
    small_q80_body<SmallK, false, 1>(w + h * std::size_t(n_out) * blocks, x + h * blocks, y + h * std::size_t(n_out),
                                     n_in, n_out, int(blockIdx.x));
}

}  // namespace
}  // namespace basalt::kernels
