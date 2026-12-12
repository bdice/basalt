// src/models/qwen4exp/kernels/i8p_head.cu - see include/basalt/models/qwen4exp/kernels/i8p_head.hpp.
//
// A warp takes a row at a time, lane L its blocks L and L + 32 (the planes' bytes of a row read in coalesced runs), the
// next row loaded while this one is computed.  The window's activations sit in shared memory per block half, so the
// lanes' 16-byte reads are contiguous.
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "smem_opt_in.cuh"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8, NT = WARP * WPB;
constexpr int kCols = 8;            // the widest window the warp-a-row kernels take
constexpr int kWideCols = 32;       // the widest window the contiguous-row tensor-core pass takes
constexpr int VHIST = 1024;         // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;        // bins per logit unit, centred on zero
constexpr int VTARGET = 2048;       // target disjoint warp-chunk maxima in the histogram (independent of SM count)
constexpr int kListCap = 1024;      // rows per block of the exact pass over a list

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[kCols][VHIST];
    float thr[kCols];
    unsigned done;
};

// prefill/i8_gemm's epilogue (i8_value): the int32 sum, then the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }

// lane L's blocks of a row (L and L + 32): bits 2..7, and with Low bits 0..1
template <bool Low, bool Stream>
__device__ __forceinline__ void load_row(const uint8_t* __restrict__ row, int lane, i8p::Block (&b)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        const uint4* n = reinterpret_cast<const uint4*>(row + i8p::nib_at(blk));
        const uint2* t = reinterpret_cast<const uint2*>(row + i8p::top_at(blk));
        const uint2* l = reinterpret_cast<const uint2*>(row + i8p::low_at(blk));
        if constexpr (Stream) {
            b[i].nib = __ldcs(n);
            b[i].top = __ldcs(t);
            if constexpr (Low) b[i].low = __ldcs(l);
        } else {
            b[i].nib = __ldg(n);
            b[i].top = __ldg(t);
            if constexpr (Low) b[i].low = __ldg(l);
        }
    }
}

// the window's codes in shared memory, [column][half of a block][block]: lane L's reads of a block are contiguous.
// x is the launch before's output: plain loads (no __ldg), after the wait.
template <int NC>
__device__ __forceinline__ void load_x(const int8_t* x, int4 (&sx)[kCols][2][i8p::kBlocks]) {
    for (int i = threadIdx.x; i < NC * 2 * i8p::kBlocks; i += blockDim.x) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        sx[j][h][b] = *reinterpret_cast<const int4*>(x + (size_t) j * i8p::kIn + 32 * b + 16 * h);
    }
}

// a block's eight words against the column's 32 codes of that block
__device__ __forceinline__ int dot_block(const uint32_t (&w)[8], int4 a, int4 e, int s) {
    s = __dp4a((int) w[0], a.x, s);
    s = __dp4a((int) w[1], a.y, s);
    s = __dp4a((int) w[2], a.z, s);
    s = __dp4a((int) w[3], a.w, s);
    s = __dp4a((int) w[4], e.x, s);
    s = __dp4a((int) w[5], e.y, s);
    s = __dp4a((int) w[6], e.z, s);
    return __dp4a((int) w[7], e.w, s);
}

// The row's exact sums for NC columns, summed over the warp: every lane ends with all of them.
template <int NC>
__device__ __forceinline__ void row_sums(const i8p::Block (&b)[2], const int4 (&sx)[kCols][2][i8p::kBlocks], int lane,
                                         int (&s)[NC]) {
    uint32_t q[2][8];
    i8p::codes(b[0], q[0]);
    i8p::codes(b[1], q[1]);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        int v = dot_block(q[0], sx[j][0][lane], sx[j][1][lane], 0);
        v = dot_block(q[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
        s[j] = __reduce_add_sync(0xffffffffu, v);
    }
}

// The exact pass.  Every row (k null or 0): one resident wave walks the rows (ids[i], or i), a warp a row, the next row
// loaded while this one is computed.  Otherwise a slice of rows per block: the (row, column) pairs whose upper edge in y
// reaches the column's threshold, a warp per listed row.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_rows_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                  const int8_t* x, const float* xs, float* __restrict__ y, int n_rows,
                                                  int ld, const int32_t* ids, int per_block, const int* __restrict__ k,
                                                  const VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ float sa[kCols];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    i8p::Block cur[2], nxt[2];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        // the weights are constant: the first row before the wait (a listed row's id may be the launch before's output)
        if (ids == nullptr && row0 < n_rows) load_row<true, true>(w + (size_t) row0 * i8p::kRowBytes, lane, cur);
        pdl_wait();
        if (ids != nullptr && row0 < n_rows)
            load_row<true, false>(w + (size_t) max(ids[row0], 0) * i8p::kRowBytes, lane, cur);
        load_x<NC>(x, sx);
        if (tid < NC) sa[tid] = xs[tid];
        __syncthreads();
        for (int i = row0; i < n_rows; i += stride) {
            const int r = ids != nullptr ? max(ids[i], 0) : i;
            if (i + stride < n_rows) {
                const int rn = ids != nullptr ? max(ids[i + stride], 0) : i + stride;
                if (ids != nullptr) load_row<true, false>(w + (size_t) rn * i8p::kRowBytes, lane, nxt);
                else load_row<true, true>(w + (size_t) rn * i8p::kRowBytes, lane, nxt);
            }
            int s[NC];
            row_sums<NC>(cur, sx, lane, s);
            const float swr = __ldg(sw + r);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * ld + i] = i8_value(s[j], sa[j], swr);
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
        return;
    }
    pdl_wait();
    const int r0 = blockIdx.x * per_block, r1 = min(n_rows, r0 + per_block);
    load_x<NC>(x, sx);
    if (tid < NC) sa[tid] = xs[tid];
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * ld + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) load_row<true, false>(w + (size_t) (r0 + (int) (list[warp] & 0xffffu)) * i8p::kRowBytes, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n)
            load_row<true, false>(w + (size_t) (r0 + (int) (list[i + WPB] & 0xffffu)) * i8p::kRowBytes, lane, nxt);
        int s[NC];
        row_sums<NC>(cur, sx, lane, s);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
        const float swr = __ldg(sw + r);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * ld + r] = i8_value(s[j], sa[j], swr);
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
}

// Flush one warp's disjoint chunk of rows' maximum lower edges into the histogram (lane j holds column j's).
template <int NC>
__device__ __forceinline__ void emit_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (lane == j && !bad[j] && lmax[j] > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax[j], -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// Every row's upper edge into y; each warp flushes disjoint row-chunk maximum lower edges to the histogram, and the last
// block turns the histogram into the columns' thresholds: the lower edge of the bin holding the K-th largest chunk
// maximum, at or below the K-th largest lower edge and so at or below the K-th largest exact logit.  Warps and chunks
// hold disjoint rows, so their maxima are K distinct rows' edges.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_screen_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                    const int8_t* x, const float* xs, float* __restrict__ y, int n_out,
                                                    const int* __restrict__ k, VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ int off[kCols][2];   // the sum's offsets of the lower and the upper edge: -128 sum x + 3 sum_{x<0|x>0} x
    __shared__ float sa[kCols];
    __shared__ int bad[kCols];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    i8p::Block cur[2], nxt[2];
    if (keep != 0 && row0 < n_out) load_row<false, true>(w + (size_t) row0 * i8p::kRowBytes, lane, cur);   // constant
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    load_x<NC>(x, sx);
    if (tid < NC) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;   // not finite: every row exact
    }
    __syncthreads();
    // the column sums: a warp a column, lane L its blocks L and L + 32 (|x| <= 127)
    for (int j = warp; j < NC; j += WPB) {
        int sum = 0, sabs = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int4 v = sx[j][h][lane + 32 * i];
                const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sum = __dp4a(vv[c], 0x01010101, sum);
                    sabs = __dp4a((int) __vabs4((unsigned) vv[c]), 0x01010101, sabs);
                }
            }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {   // sum_{x<0} x = (sum - sum |x|) / 2, sum_{x>0} x = (sum + sum |x|) / 2: both exact
            off[j][0] = -128 * sum + 3 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 3 * ((sum + sabs) / 2);
        }
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    const int lo = lane < NC ? off[lane][0] : 0, hi = lane < NC ? off[lane][1] : 0;
    const float sal = lane < NC ? sa[lane] : 0.0f;
    for (int row = row0; row < n_out; row += stride) {
        if (row + stride < n_out) load_row<false, true>(w + (size_t) (row + stride) * i8p::kRowBytes, lane, nxt);
        uint32_t h[2][8];
        i8p::hi6(cur[0], h[0]);
        i8p::hi6(cur[1], h[1]);
        int c = 0;   // lane j: column j's sum of (u >> 2) x
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            int v = dot_block(h[0], sx[j][0][lane], sx[j][1][lane], 0);
            v = dot_block(h[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
            v = __reduce_add_sync(0xffffffffu, v);
            if (lane == j) c = v;
        }
        if (lane < NC) {
            const float swr = __ldg(sw + row);
            y[(size_t) lane * n_out + row] = i8_value(4 * c + hi, sal, swr);
            const float l = i8_value(4 * c + lo, sal, swr);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) lmax[j] = fmaxf(lmax[j], l);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
        if (++sub_cnt == chunk) {
            emit_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without a finite scale: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
}

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Wide-window (9..32 columns) exact tensor-core pass over row-split bit planes ([1024B nib | 512B top | 512B low]):
// BR = 16 rows/CTA loaded contiguously via __ldcs (2048B/row), 2 K-split warps x 4 column warps, coalesced epilogue.
__global__ void __launch_bounds__(NT, 2) i8p_mma_exact_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                              const int8_t* x, const float* xs, float* __restrict__ y,
                                                              int n_out, int ncols) {
    constexpr int BR = 16;
    constexpr int kRowStride = i8p::kRowBytes + 16;   // +4 banks mod 32: eliminates 8-way smem bank conflicts

    __shared__ __align__(16) uint8_t sw_buf[BR][kRowStride];
    __shared__ union {
        int i[4][8][17];
        float f[4][8][17];
    } ep;
    __shared__ float sa[kWideCols];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = (int) blockIdx.x * BR, stride = (int) gridDim.x * BR;

    auto load_16 = [&](int row_base) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int lr = warp * 2 + s;
            const int r = min(row_base + lr, n_out - 1);
            const uint4* src = reinterpret_cast<const uint4*>(w + (size_t) r * i8p::kRowBytes);
            uint4* dst = reinterpret_cast<uint4*>(sw_buf[lr]);
            dst[lane] = __ldcs(src + lane);
            dst[32 + lane] = __ldcs(src + 32 + lane);
            dst[64 + lane] = __ldcs(src + 64 + lane);
            dst[96 + lane] = __ldcs(src + 96 + lane);
        }
    };

    if (row0 < n_out) load_16(row0);
    pdl_wait();
    if (tid < ncols) sa[tid] = xs[tid];
    __syncthreads();

    const int wk = warp >> 2, wc = warp & 3;
    const int g = lane >> 2, q4 = lane & 3;
    const int col_b = wc * 8 + g;
    const int8_t* xb = x + (size_t) (col_b < ncols ? col_b : 0) * i8p::kIn + wk * 1024 + 4 * q4;
    const int col0 = wc * 8 + 2 * q4, col1 = col0 + 1;
    const float sa0 = col0 < ncols ? sa[col0] : 0.0f, sa1 = col1 < ncols ? sa[col1] : 0.0f;
    const int nib_sh = (q4 & 1) << 2, b2_sh = q4 << 1, p_lo = q4 >> 1;
    const int blk0 = wk * 32;
    const uint8_t* p0 = sw_buf[g];
    const uint8_t* p1 = sw_buf[g + 8];

    for (int row_base = row0; row_base < n_out; row_base += stride) {
        if (row_base > row0) {
            load_16(row_base);
            __syncthreads();
        }
        int acc[4] = {0, 0, 0, 0};
#pragma unroll 4
        for (int b = 0; b < 32; ++b) {
            const int blk = blk0 + b;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + 32 * b);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 32 * b + 16);

            const uint32_t n00 = *reinterpret_cast<const uint32_t*>(p0 + 16 * blk + 4 * p_lo);
            const uint32_t n02 = *reinterpret_cast<const uint32_t*>(p0 + 16 * blk + 4 * (p_lo + 2));
            const uint32_t t00 = *reinterpret_cast<const uint32_t*>(p0 + 1024 + 8 * blk);
            const uint32_t t01 = *reinterpret_cast<const uint32_t*>(p0 + 1024 + 8 * blk + 4);
            const uint32_t l00 = *reinterpret_cast<const uint32_t*>(p0 + 1536 + 8 * blk);
            const uint32_t l01 = *reinterpret_cast<const uint32_t*>(p0 + 1536 + 8 * blk + 4);
            uint32_t a0 = ((n00 >> nib_sh) & 0x0F0F0F0Fu) | (((t00 >> b2_sh) & 0x03030303u) << 4);
            uint32_t a2 = ((n02 >> nib_sh) & 0x0F0F0F0Fu) | (((t01 >> b2_sh) & 0x03030303u) << 4);
            a0 = ((a0 << 2) | ((l00 >> b2_sh) & 0x03030303u)) ^ 0x80808080u;
            a2 = ((a2 << 2) | ((l01 >> b2_sh) & 0x03030303u)) ^ 0x80808080u;

            const uint32_t n10 = *reinterpret_cast<const uint32_t*>(p1 + 16 * blk + 4 * p_lo);
            const uint32_t n12 = *reinterpret_cast<const uint32_t*>(p1 + 16 * blk + 4 * (p_lo + 2));
            const uint32_t t10 = *reinterpret_cast<const uint32_t*>(p1 + 1024 + 8 * blk);
            const uint32_t t11 = *reinterpret_cast<const uint32_t*>(p1 + 1024 + 8 * blk + 4);
            const uint32_t l10 = *reinterpret_cast<const uint32_t*>(p1 + 1536 + 8 * blk);
            const uint32_t l11 = *reinterpret_cast<const uint32_t*>(p1 + 1536 + 8 * blk + 4);
            uint32_t a1 = ((n10 >> nib_sh) & 0x0F0F0F0Fu) | (((t10 >> b2_sh) & 0x03030303u) << 4);
            uint32_t a3 = ((n12 >> nib_sh) & 0x0F0F0F0Fu) | (((t11 >> b2_sh) & 0x03030303u) << 4);
            a1 = ((a1 << 2) | ((l10 >> b2_sh) & 0x03030303u)) ^ 0x80808080u;
            a3 = ((a3 << 2) | ((l11 >> b2_sh) & 0x03030303u)) ^ 0x80808080u;

            mma_s8(acc, a0, a1, a2, a3, b0, b1);
        }

        if (wk == 1) {
            ep.i[wc][2 * q4][g] = acc[0];
            ep.i[wc][2 * q4 + 1][g] = acc[1];
            ep.i[wc][2 * q4][g + 8] = acc[2];
            ep.i[wc][2 * q4 + 1][g + 8] = acc[3];
        }
        __syncthreads();
        if (wk == 0) {
            acc[0] += ep.i[wc][2 * q4][g];
            acc[1] += ep.i[wc][2 * q4 + 1][g];
            acc[2] += ep.i[wc][2 * q4][g + 8];
            acc[3] += ep.i[wc][2 * q4 + 1][g + 8];
            const int r0 = row_base + g, r1 = r0 + 8;
            const float sw0 = r0 < n_out ? __ldg(sw + r0) : 0.0f;
            const float sw1 = r1 < n_out ? __ldg(sw + r1) : 0.0f;
            ep.f[wc][2 * q4][g] = i8_value(acc[0], sa0, sw0);
            ep.f[wc][2 * q4 + 1][g] = i8_value(acc[1], sa1, sw0);
            ep.f[wc][2 * q4][g + 8] = i8_value(acc[2], sa0, sw1);
            ep.f[wc][2 * q4 + 1][g + 8] = i8_value(acc[3], sa1, sw1);
            __syncwarp();
            const int sr = lane & 15, sc_half = lane >> 4;
            const int out_r = row_base + sr;
            if (out_r < n_out) {
#pragma unroll
                for (int cp = 0; cp < 4; ++cp) {
                    const int lc = cp * 2 + sc_half;
                    const int gc = wc * 8 + lc;
                    if (gc < ncols) y[(size_t) gc * n_out + out_r] = ep.f[wc][lc][sr];
                }
            }
        }
        __syncthreads();
    }
}

int wide_exact_grid() {
    static std::atomic<int> g[64];
    const int dev = opt_in_device("i8p head wide");
    int v = g[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        v = g[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int sms = 0, a = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_mma_exact_kernel, NT, 0);
            v = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev].store(v, std::memory_order_release);
        }
    }
    return v;
}

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its
// thresholds, do not depend on the window's width), the exact pass's for its own column count.
template <int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("i8p head");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_kernel<kCols>, NT, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NC>, NT, 0);
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Act {
    const int8_t* codes;
    const float* scales;
};
Act act_of(const void* x_key, int n_in, int ncols) {
    const void* p = w8a8_act(x_key, n_in, ncols);
    return Act{static_cast<const int8_t*>(p), basalt::prefill::i8::plane_scales(const_cast<void*>(p), ncols, n_in)};
}
const float* row_scales(const void* planes, int n_out) {
    return basalt::prefill::i8::plane_scales(const_cast<void*>(planes), n_out, i8p::kIn);
}

// the exact pass over n_rows rows (ids, or every row), or with k the screen and the listed rows
template <int NC>
void launch(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, const int* k,
            VScratch* vs, cudaStream_t s) {
    int screen = 0, grid = 0;
    grids<NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(i8p_screen_kernel<NC>, dim3((unsigned) screen), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, k, vs);
    if ((long long) grid * kListCap < n_rows) grid = (n_rows + kListCap - 1) / kListCap;
    const int per_block = (n_rows + grid - 1) / grid;
    grid = (n_rows + per_block - 1) / per_block;
    launch_pdl(i8p_rows_kernel<NC>, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld, ids,
               per_block, k, (const VScratch*) vs);
}

void launch_cols(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, int ncols,
                 const int* k, VScratch* vs, cudaStream_t s) {
    switch (ncols) {
        case 1: launch<1>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 2: launch<2>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 3: launch<3>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 4: launch<4>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 5: launch<5>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 6: launch<6>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 7: launch<7>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        default: launch<8>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
    }
}

// one block of NT threads per WPB rows, a warp a row: the row read whole, then written back as planes
__global__ void __launch_bounds__(NT) i8p_pack_kernel(uint8_t* __restrict__ w, int64_t n) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * WPB + (threadIdx.x >> 5);
    if (r >= n) return;
    uint8_t* row = w + r * i8p::kRowBytes;
    uint8_t u[2][32];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4* src = reinterpret_cast<const uint4*>(row + 32 * (lane + 32 * i));
        const uint4 a = src[0], b = src[1];
        const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int k = 0; k < 32; ++k) u[i][k] = (uint8_t) ((v[k / 4] >> (8 * (k % 4))) & 0xffu) ^ 0x80u;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        uint32_t nib[4], top[2], low[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                x |= ((uint32_t) ((u[i][8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[i][8 * p + 4 + j] >> 2) & 15u) << 4))
                     << (8 * j);
            nib[p] = x;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t t = 0, l = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t v = u[i][16 * h + 4 * k + j];
                    t |= (v >> 6) << (8 * j + 2 * k);
                    l |= (v & 3u) << (8 * j + 2 * k);
                }
            top[h] = t;
            low[h] = l;
        }
        *reinterpret_cast<uint4*>(row + i8p::nib_at(blk)) = make_uint4(nib[0], nib[1], nib[2], nib[3]);
        *reinterpret_cast<uint2*>(row + i8p::top_at(blk)) = make_uint2(top[0], top[1]);
        *reinterpret_cast<uint2*>(row + i8p::low_at(blk)) = make_uint2(low[0], low[1]);
    }
}

void need(bool ok, const char* who, int n_in, int n_out, int ncols) {
    if (!ok) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
}

}  // namespace

bool i8p_supported(int n_in) { return n_in == i8p::kIn; }

void i8p_pack(void* plane, int n_in, int64_t n, void* stream) {
    need(i8p_supported(n_in), "i8p_pack", n_in, (int) n, 0);
    if (n <= 0) return;
    i8p_pack_kernel<<<(unsigned) ((n + WPB - 1) / WPB), NT, 0, (cudaStream_t) stream>>>((uint8_t*) plane, n);
    check("i8p_pack");
}

void i8p_head(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && ncols >= 1 && planes && y, "i8p_head", n_in, n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    if (ncols <= kCols)
        launch_cols((const uint8_t*) planes, row_scales(planes, n_out), x, y, n_out, n_out, nullptr, ncols, nullptr, nullptr,
                    (cudaStream_t) stream);
    else if (ncols <= kWideCols)
        launch_pdl(i8p_mma_exact_kernel, dim3((unsigned) wide_exact_grid()), dim3(NT), 0, (cudaStream_t) stream,
                   (const uint8_t*) planes, row_scales(planes, n_out), x.codes, x.scales, y, n_out, ncols);
    else {   // a wider window on the int8 tensor cores: prefill/i8_gemm's product, its stages decoded from the planes
        const basalt::prefill::i8::Segment seg{planes, n_out, y, n_out, nullptr, true};
        basalt::prefill::i8::gemm_segmented(&seg, 1, n_in, w8a8_act(x_key, n_in, ncols), ncols,
                                            basalt::prefill::i8::Epilogue::Store, stream);
    }
    check("i8p_head");
}

void i8p_head_rows(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols,
                   float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_rows > 0 && ncols >= 1 && ncols <= kCols && planes && ids && y,
         "i8p_head_rows", n_in, n_out, ncols);
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_rows, n_rows, ids,
                ncols, nullptr, nullptr, (cudaStream_t) stream);
    check("i8p_head_rows");
}

size_t i8p_vhead_scratch_bytes() { return sizeof(VScratch); }
int i8p_vhead_columns() { return kCols; }

void i8p_vhead(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k,
               void* scratch, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && ncols >= 1 && ncols <= kCols && planes && y &&
             k && scratch,
         "i8p_vhead", n_in, n_out, ncols);
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_out, n_out, nullptr,
                ncols, k, (VScratch*) scratch, (cudaStream_t) stream);
    check("i8p_vhead");
}

}  // namespace basalt::kernels
