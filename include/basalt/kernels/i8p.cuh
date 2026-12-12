// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// A row keeps its 2048 bytes as three contiguous bit planes (like q80p.cuh): bits 2..5 (nibbles, 16 bytes per
// 32-value block -> [0..1023]), then bits 6..7 (top 2 bits, 8 bytes per block -> [1024..1535]), then bits 0..1 (low 2
// bits, 8 bytes per block -> [1536..2047]), each block in q80p's arrangement (q80p.cuh).  A screen reads the contiguous
// first 1536 bytes of every row and skips the trailing 512-byte low plane cleanly; the scales are untouched.
#pragma once

#include "basalt/kernels/q80p.cuh"

#include <cstdint>

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                 // values a row
constexpr int kBlocks = kIn / 32;
constexpr int kRowBytes = kIn;
constexpr int kTile = 128;                // values per TMA stage
// byte offsets of block b's planes in a row
__host__ __device__ constexpr int nib_at(int b) { return 16 * b; }
__host__ __device__ constexpr int top_at(int b) { return 1024 + 8 * b; }
__host__ __device__ constexpr int low_at(int b) { return 1536 + 8 * b; }

// The raw words of block b of a row: its four nibble words, its two words of bits 6..7 and of bits 0..1.
struct Block {
    uint4 nib;
    uint2 top, low;
};

// The block's codes u >> 2, one per byte: h[2p] values 8p..8p+3, h[2p + 1] values 8p+4..8p+7.
__device__ __forceinline__ void hi6(const Block& b, uint32_t (&h)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) q80p::hi6(n[p], t[p >> 1], p, h[2 * p], h[2 * p + 1]);
}

// The block's int8 codes as the int8 row holds them, four a word in the same order as hi6.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y}, l[2] = {b.low.x, b.low.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int v0, v1;
        q80p::codes(n[p], t[p >> 1], l[p >> 1], p, v0, v1);
        q[2 * p] = (uint32_t) v0;
        q[2 * p + 1] = (uint32_t) v1;
    }
}

}  // namespace basalt::kernels::i8p
