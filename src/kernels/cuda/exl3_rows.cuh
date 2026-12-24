// src/kernels/cuda/exl3_rows.cuh - the rows kernels of exl3_kernels.cu: the trellis rows products on tensor cores for
// the EXL3 rates and the multi-rate PAIR1 kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_in_out.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].
template<int K2, int N, bool NARROW>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    constexpr int W = tile_words<K2, N>();
    using LW = LaneWin<K2, N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (N > 0) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * tile_stride<K2, N>();
                uint32_t w[4][LW::NW];
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t st[8], a[4];
                    lw.states(w[i], st);
                    tile_frag<K2, N>(st, a);
                    mma16816(dh, a, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                }
            }
        } else {
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4) band_rows<K2, N, true>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    else band_rows<K2, N, false>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16]) {
    constexpr int W = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    pdl_launch_dependents();
    pdl_wait();
    if ((int) by < ng && (N == 0 || (band & 1) == 0)) {   // PAIR1 pair-row (2*W) covers bands 2k and 2k+1 together
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const bool g0_live = a.grp_start[g0] < a.grp_start[g0 + 1];
        if (!g0_live && (int) by + (int) gridDim.y >= ng) return;
        if (g0_live) {
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
            const char* t0 = (const char*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                             band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
            for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
        }
    }
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + m * a.mat_stride) +
                                band_words<K2, N>(band, kt_n);
        for (int e = e0; e < e1; e += 8)
            band_entries<K2, N, NWARP>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                       band, part);
    }
}

template<int K2, int N, int NWARP>
__global__ void __launch_bounds__(32 * NWARP) exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    exl3_rows_stage<K2, N, NWARP>(a, blockIdx.x, blockIdx.y, part);
}

}  // namespace
}  // namespace basalt::kernels

#include "exl3_rows_v8.cuh"
