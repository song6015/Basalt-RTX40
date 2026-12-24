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

// Single-dispatch multi-rate PAIR1 kernel for exl3_expert_grouped_v8: fuses all PAIR1 rate buckets of one
// matrix pass (GU or Down) into one grid (n_mat * bands, total_groups). Every block owns one expert `g`, so
// rate N and PairRow are block-uniform (0% warp divergence); N <= 42 (KIND=1, NW=2) and N >= 44 (KIND=2, NW=4)
// execute concurrently across different SMs.
constexpr int kMaxPairV8Buckets = 21;

struct PairV8Bucket {
    int32_t off;       // cumulative group start in [0 .. total_groups)
    int32_t end;       // cumulative group end in [0 .. total_groups)
    int32_t idx_off;   // start offset in grp_idx[] (= Exl3RateBucket::off)
    int32_t n;         // PAIR1 rate N in 24..64 (even)
    size_t up_off;     // gate->up byte stride (GU only; 0 for Down)
    uint32_t mult;     // pre-resolved PAIR1 multiplier
    uint32_t mask0;    // pre-resolved PAIR1 mask0
    uint32_t mask1;    // pre-resolved PAIR1 mask1 (half-swapped for rot == 19 -> always rot == 3)
};

struct PairV8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;   // nullptr for GU, grp_down_off for Down
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};

__device__ __forceinline__ uint32_t bfe16(uint32_t v, uint32_t pos) { return (v >> pos) & 0xffffu; }

template<int KIND>
struct PairLaneWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if constexpr (KIND == 1) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(bfe16(v, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v, d[2]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(bfe16(v, d[1]), mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3(bfe16(v0, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v1, d[1]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) n;
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) n;
            uint32_t w[4][LW::NW];
            uint2 h[4], l[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) n + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                lw.frag(w[i], mult, mask0, mask1, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_pair_dyn<KIND, true>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                       row0, nc, n_in, part[warp], lane);
    else
        band_rows_pair_dyn<KIND, false>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                        row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_kernel(PairV8Args a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    if ((int) blockIdx.y < a.total_groups && (band & 1) == 0) {
        int b0 = 0;
        while (b0 + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b0].end) ++b0;
        const PairV8Bucket& bk0 = a.buckets[b0];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                         ((size_t) (band >> 1) * (size_t) kt_n * (size_t) bk0.n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * bk0.n * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        if (n <= 42) {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

struct PairV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int is_down;
};

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_dev_kernel(
    PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    // Prefetch the first active group's band weights into L2 while waiting for exl3_in / exl3_mid to finish; the plan
    // arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    if ((band & 1) == 0) {
        const int ng0 = *a.n_groups;
        if ((int) blockIdx.y < ng0) {
            const int e0 = a.grp_start[blockIdx.y];
            if (e0 < a.grp_start[blockIdx.y + 1]) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    const Exl3ExpertDesc& d0 = a.descs[ex0];
                    const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                    const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                    const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     ((size_t) (band >> 1) * (size_t) kt_n * (size_t) n0) * sizeof(uint32_t);
                    for (int o = 128 * threadIdx.x; o < kt_n * n0 * 4; o += 128 * blockDim.x)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
                }
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

template<int KIND>
struct Mul1LaneWin {
    static constexpr int NW = KIND == 1 ? 2 : (KIND == 2 ? 4 : 6);
    int idx[NW];
    int sh[KIND == 1 ? 1 : 2];
    int off[8];
    __device__ __forceinline__ Mul1LaneWin(int lane, int k2) {
        const int W = 4 * k2;
        const int e0 = 4 * lane * k2;
        int end[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) end[i] = step_end(k2, i);
        if constexpr (KIND == 1) {
            const int e = e0 + end[7];
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
#pragma unroll
            for (int i = 0; i < 8; ++i) off[i] = end[7] - end[i];
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int e = e0 + end[4 * g + 3];
                const int hi = (e - 1) >> 5;
                const int m1 = hi == 0 ? W - 1 : hi - 1;
                sh[g] = ((hi + 1) << 5) - e;
                if constexpr (KIND == 2) {
                    idx[2 * g] = hi;
                    idx[2 * g + 1] = m1;
                } else {
                    idx[3 * g] = hi;
                    idx[3 * g + 1] = m1;
                    idx[3 * g + 2] = m1 == 0 ? W - 1 : m1 - 1;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) off[4 * g + i] = end[4 * g + 3] - end[4 * g + i];
            }
        }
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i] = (v >> off[i]) & 0xffffu;
        } else if constexpr (KIND == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
#pragma unroll
                for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> off[4 * g + i]) & 0xffffu;
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t x = ((uint64_t) w[3 * g + 1] << 32) | w[3 * g];
                const uint64_t hi_w = sh[g] == 0 ? 0ull : ((uint64_t) w[3 * g + 2] << (64 - sh[g]));
                const uint64_t v = (x >> sh[g]) | hi_w;
#pragma unroll
                for (int i = 0; i < 4; ++i) st[4 * g + i] = (uint32_t) (v >> off[4 * g + i]) & 0xffffu;
            }
        }
    }
};

template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_mul1_dyn(const uint32_t* __restrict__ tiles, int k2, int b0, int b1,
                                                   const ActRef& x, size_t row0, int nc, int n_in, float (*part)[16],
                                                   int lane) {
    using LW = Mul1LaneWin<KIND>;
    const LW lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad, W = 4 * k2;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) W;
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (KIND == 3) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) W;
                uint32_t w[4][LW::NW];
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) W + lw.idx[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t st[8], a[4];
                    lw.states(w[i], st);
                    tile_frag<0, 0>(st, a);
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
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + (size_t) i * (size_t) W + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<0, 0>(st, a);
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
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_mul1_dyn(const uint32_t* __restrict__ tiles, int k2, const ActRef& x,
                                                      size_t row0, int nc, int n_in, float* __restrict__ out,
                                                      int n_out, int band, float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_mul1_dyn<KIND, true>(tiles, k2, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in,
                                       part[warp], lane);
    else
        band_rows_mul1_dyn<KIND, false>(tiles, k2, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in,
                                        part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

struct Mul1V8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3GatelessDesc* descs;
    ActRef x;
    float* out;
    int n_in, n_out;
    int is_down;
};

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_mul1_rows_v8_dev_kernel(
    Mul1V8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int band = (int) blockIdx.x, kt_n = a.n_in / 16;
    pdl_launch_dependents();
    const int ng0 = *a.n_groups;
    if ((int) blockIdx.y < ng0) {
        const int e0 = a.grp_start[blockIdx.y];
        if (e0 < a.grp_start[blockIdx.y + 1]) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3GatelessDesc& d0 = a.descs[ex0];
                const int k2_0 = a.is_down ? (int) d0.down_k2 : (int) d0.up_k2;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) 0;
                const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                 (size_t) band * (size_t) kt_n * (size_t) (4 * k2_0) * sizeof(uint32_t);
                for (int o = 128 * threadIdx.x; o < kt_n * (4 * k2_0) * 4; o += 128 * blockDim.x)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = a.is_down ? (int) d.down_k2 : (int) d.up_k2;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) 0;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2);
        const bool more_groups = g + (int) gridDim.y < ng;
        if (k2 <= 4) {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<1, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else if (k2 <= 10) {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<2, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<3, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

__device__ __forceinline__ uint4 exl3_ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

template<int KIND>
__device__ __forceinline__ void exl3_states_smem(const uint32_t* sm_tile, const Mul1LaneWin<KIND>& lw,
                                                 uint32_t (&st)[8]) {
    uint32_t w[Mul1LaneWin<KIND>::NW];
#pragma unroll
    for (int j = 0; j < Mul1LaneWin<KIND>::NW; ++j) w[j] = sm_tile[lw.idx[j]];
    lw.states(w, st);
}

// Evaluate Hadamard blocks [b_abs0, b_abs0 + b_count) using tiles preloaded in SMEM starting at sm_blocks
// (where block b_abs0 starts at sm_blocks[b_rel0 * 8 * 4 * k2]).
template<int KIND, bool NARROW, bool DIRECT_OUT>
__device__ __forceinline__ void exl3_smem_band_eval(
    const uint32_t* __restrict__ sm_blocks, int k2, int b_rel0, int b_count, int b_abs0, const ActRef& x,
    size_t row0, int nc, int n_in, float* __restrict__ out, int n_out, int band, float (*part)[16], int lane) {
    using LW = Mul1LaneWin<KIND>;
    const LW lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad, W = 4 * k2;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int bi = 0; bi < b_count; ++bi) {
        const int b = b_abs0 + bi;
        const uint32_t* __restrict__ tb = sm_blocks + (size_t) (8 * (b_rel0 + bi)) * (size_t) W;
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        uint2 h[8], l[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = __ldg(xh + 32 * b + 4 * i);
            if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            exl3_states_smem<KIND>(tb + (size_t) i * (size_t) W, lw, st);
            tile_frag<0, 0>(st, a);
            mma16816(dh, a, h[i].x, h[i].y);
            if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if constexpr (DIRECT_OUT) {
        if (ec0 < nc) {
            out[(size_t) ec0 * n_out + 16 * band + gid] = run[0];
            out[(size_t) ec0 * n_out + 16 * band + gid + 8] = run[2];
        }
        if (ec1 < nc) {
            out[(size_t) ec1 * n_out + 16 * band + gid] = run[1];
            out[(size_t) ec1 * n_out + 16 * band + gid + 8] = run[3];
        }
    } else {
        if (ec0 < nc) {
            part[ec0][gid] = run[0];
            part[ec0][gid + 8] = run[2];
        }
        if (ec1 < nc) {
            part[ec1][gid] = run[1];
            part[ec1][gid + 8] = run[3];
        }
    }
}

// Coalesced SMEM-uint4 per-warp Hadamard-block kernel (1 warp = 1 band, no cross-warp K split).
// Supports k2 in 2..16 via [WPB][128] uint4s (8 KiB total SMEM at WPB=4). Ideal for narrow-K UP at low active groups.
template<int V> struct Exl3IntTag { static constexpr int value = V; };
template<bool V> struct Exl3BoolTag { static constexpr bool value = V; };

template<int WPB, int MIN_BLKS>
__global__ void __launch_bounds__(32 * WPB, MIN_BLKS) exl3_up_warpblock_smem_kernel(Mul1V8DevArgs a) {
    __shared__ uint4 sm4[WPB][128];
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band = (int) blockIdx.x * WPB + warp;
    if (16 * band >= a.n_out) return;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;
    uint32_t* my_sm = reinterpret_cast<uint32_t*>(sm4[warp]);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = a.is_down ? (int) d.down_k2 : (int) d.up_k2;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) 0;
        const int blk_u4 = 8 * k2;
        const uint4* base4 = reinterpret_cast<const uint4*>(
            (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2));
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            float* out_e = a.out + (size_t) e * a.n_out;
            auto run_e = [&](auto tag_k, auto tag_n) {
                constexpr int KIND = decltype(tag_k)::value;
                constexpr bool NARROW = decltype(tag_n)::value;
                using LW = Mul1LaneWin<KIND>;
                const LW lw(lane, k2);
                const int gid = lane >> 2, tig = lane & 3, W = 4 * k2;
                const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
                for (int b = 0; b < nb; ++b) {
                    const uint4* bsrc = base4 + (size_t) b * (size_t) blk_u4;
                    for (int idx = lane; idx < blk_u4; idx += 32) sm4[warp][idx] = exl3_ld_cs_u4(bsrc + idx);
                    __syncwarp();
                    const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                    float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                    uint2 h[8], l[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        h[i] = __ldg(xh + 32 * b + 4 * i);
                        if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t st[8], a4[4];
                        exl3_states_smem<KIND>(my_sm + (size_t) i * (size_t) W, lw, st);
                        tile_frag<0, 0>(st, a4);
                        mma16816(dh, a4, h[i].x, h[i].y);
                        if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                    }
                    __syncwarp();
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                        if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
                    }
                }
                float run[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
                if (NARROW && tig >= 2) return;
                if (ec0 < nc) {
                    out_e[(size_t) ec0 * a.n_out + 16 * band + gid] = run[0];
                    out_e[(size_t) ec0 * a.n_out + 16 * band + gid + 8] = run[2];
                }
                if (ec1 < nc) {
                    out_e[(size_t) ec1 * a.n_out + 16 * band + gid] = run[1];
                    out_e[(size_t) ec1 * a.n_out + 16 * band + gid + 8] = run[3];
                }
            };
            if (k2 <= 4) {
                if (nc <= 4) run_e(Exl3IntTag<1>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<1>{}, Exl3BoolTag<false>{});
            } else if (k2 <= 10) {
                if (nc <= 4) run_e(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
            } else {
                if (nc <= 4) run_e(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
            }
        }
    }
}

// Cooperative full-band SMEM-uint4 kernel for narrow-K UP (nb = 6, WPB = BW warps = BW bands).
// Loads all BW consecutive bands in a single coalesced uint4 sweep (<= 24 KiB dynamic SMEM at BW=4, k2<=8).
// For k2 > 8, falls back to chunked 3-block rounds inside the same 24 KiB SMEM budget.
template<int BW, int MIN_BLKS>
__global__ void __launch_bounds__(32 * BW, MIN_BLKS) exl3_up_fullband_smem_kernel(Mul1V8DevArgs a) {
    extern __shared__ uint4 sm4[];
    uint32_t* sm32 = reinterpret_cast<uint32_t*>(sm4);
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band0 = (int) blockIdx.x * BW;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = (int) d.up_k2;
        const int band = band0 + warp;
        if (k2 <= 8 && a.n_in == 768) {
            const size_t band_u4 = (size_t) kt_n * (size_t) k2;
            const size_t tot_u4 = (size_t) BW * band_u4;
            const uint4* src4 = reinterpret_cast<const uint4*>(
                (const uint32_t*) (a.grp_ptr[g]) + (size_t) band0 * (size_t) kt_n * (size_t) (4 * k2));
            for (size_t idx = tid; idx < tot_u4; idx += 32 * BW) sm4[idx] = exl3_ld_cs_u4(src4 + idx);
            __syncthreads();
            const uint32_t* band_sm = sm32 + (size_t) warp * band_u4 * 4;
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                if (k2 <= 4) {
                    if (nc <= 4) exl3_smem_band_eval<1, true, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                    else exl3_smem_band_eval<1, false, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                } else {
                    if (nc <= 4) exl3_smem_band_eval<2, true, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                    else exl3_smem_band_eval<2, false, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                }
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        } else {
            // Safe 1-block-per-warp streaming for k2 > 8 (8*k2 <= 128 uint4s -> 8 KiB for 4 warps).
            const int blk_u4 = 8 * k2;
            const uint4* base4 = reinterpret_cast<const uint4*>(
                (const uint32_t*) (a.grp_ptr[g]) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2));
            uint4* my_sm4 = sm4 + (size_t) warp * 128;
            uint32_t* my_sm = reinterpret_cast<uint32_t*>(my_sm4);
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                const int kind_tag = k2 <= 10 ? 2 : 3;
                auto run_e = [&](auto tag_k, auto tag_n) {
                    constexpr int KIND = decltype(tag_k)::value;
                    constexpr bool NARROW = decltype(tag_n)::value;
                    using LW = Mul1LaneWin<KIND>;
                    const LW lw(lane, k2);
                    const int gid = lane >> 2, tig = lane & 3, W = 4 * k2;
                    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                    const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                    const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                    const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                    const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int b = 0; b < nb; ++b) {
                        const uint4* bsrc = base4 + (size_t) b * (size_t) blk_u4;
                        for (int idx = lane; idx < blk_u4; idx += 32) my_sm4[idx] = exl3_ld_cs_u4(bsrc + idx);
                        __syncwarp();
                        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                        uint2 h[8], l[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            h[i] = __ldg(xh + 32 * b + 4 * i);
                            if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint32_t st[8], a4[4];
                            exl3_states_smem<KIND>(my_sm + (size_t) i * (size_t) W, lw, st);
                            tile_frag<0, 0>(st, a4);
                            mma16816(dh, a4, h[i].x, h[i].y);
                            if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                        }
                        __syncwarp();
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
                        }
                    }
                    float run[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
                    if (NARROW && tig >= 2) return;
                    if (ec0 < nc) {
                        out_e[(size_t) ec0 * a.n_out + 16 * band + gid] = run[0];
                        out_e[(size_t) ec0 * a.n_out + 16 * band + gid + 8] = run[2];
                    }
                    if (ec1 < nc) {
                        out_e[(size_t) ec1 * a.n_out + 16 * band + gid] = run[1];
                        out_e[(size_t) ec1 * a.n_out + 16 * band + gid + 8] = run[3];
                    }
                };
                if (kind_tag == 2) {
                    if (nc <= 4) run_e(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                    else run_e(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
                } else {
                    if (nc <= 4) run_e(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                    else run_e(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
                }
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        }
    }
}

// Cooperative full/chunked SMEM-uint4 CTA kernel for wide-K DOWN (nb = 32, WPB = 8 -> 1 band/CTA).
// Loads all 32 Hadamard blocks in 1 coalesced sweep (<= 32 KiB SMEM) for k2 <= 8, or 2x16-block chunks for k2 > 8.
template<int WPB, int MIN_BLKS>
__global__ void __launch_bounds__(32 * WPB, MIN_BLKS) exl3_down_smem_kernel(Mul1V8DevArgs a) {
    extern __shared__ uint4 sm4[];
    __shared__ float part[WPB][8][16];
    uint32_t* sm32 = reinterpret_cast<uint32_t*>(sm4);
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band = (int) blockIdx.x;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = (int) d.down_k2;
        const int W = 4 * k2;
        const uint4* base4 = reinterpret_cast<const uint4*>(
            (const uint32_t*) (a.grp_ptr[g] + d.down_off) + (size_t) band * (size_t) kt_n * (size_t) W);
        if (k2 <= 8 && nb == 32) {
            constexpr int W_PER = 32 / WPB;
            const size_t chunk_u4 = (size_t) 32 * 8 * (size_t) k2;
            for (size_t idx = tid; idx < chunk_u4; idx += 32 * WPB) sm4[idx] = exl3_ld_cs_u4(base4 + idx);
            __syncthreads();
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                const int b0 = warp * W_PER;
                if (k2 <= 4) {
                    if (nc <= 4) exl3_smem_band_eval<1, true, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                    else exl3_smem_band_eval<1, false, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                } else {
                    if (nc <= 4) exl3_smem_band_eval<2, true, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                    else exl3_smem_band_eval<2, false, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                }
                __syncthreads();
                if (tid < 16 * nc) {
                    const int c = tid >> 4, o = tid & 15;
                    float v = part[0][c][o];
#pragma unroll
                    for (int w = 1; w < WPB; ++w) v += part[w][c][o];
                    out_e[(size_t) c * a.n_out + 16 * band + o] = v;
                }
                if (e + 8 < e1) __syncthreads();
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        } else {
            // 16-block chunked path (fits k2 <= 16 inside 32 KiB SMEM).
            constexpr int CH = 16;
            constexpr int W_PER = CH / WPB;
            const size_t chunk_u4 = (size_t) CH * 8 * (size_t) k2;
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                float acc_rh[4] = {0.f, 0.f, 0.f, 0.f}, acc_rl[4] = {0.f, 0.f, 0.f, 0.f};
                auto eval_chunk = [&](auto tag_k, auto tag_n) {
                    constexpr int KIND = decltype(tag_k)::value;
                    constexpr bool NARROW = decltype(tag_n)::value;
                    using LW = Mul1LaneWin<KIND>;
                    const LW lw(lane, k2);
                    const int gid = lane >> 2, tig = lane & 3;
                    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                    const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                    const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                    const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                    const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                    for (int bc = 0; bc < nb; bc += CH) {
                        const uint4* csrc = base4 + (size_t) bc * 8 * (size_t) k2;
                        for (size_t idx = tid; idx < chunk_u4; idx += 32 * WPB) sm4[idx] = exl3_ld_cs_u4(csrc + idx);
                        __syncthreads();
                        const int b0_rel = warp * W_PER;
                        for (int bi = 0; bi < W_PER; ++bi) {
                            const int b = bc + b0_rel + bi;
                            const uint32_t* tb = sm32 + (size_t) (8 * (b0_rel + bi)) * (size_t) W;
                            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                            float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                            uint2 h[8], l[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                h[i] = __ldg(xh + 32 * b + 4 * i);
                                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                uint32_t st[8], a4[4];
                                exl3_states_smem<KIND>(tb + (size_t) i * (size_t) W, lw, st);
                                tile_frag<0, 0>(st, a4);
                                mma16816(dh, a4, h[i].x, h[i].y);
                                if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                acc_rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, acc_rh[j]);
                                if constexpr (!NARROW) acc_rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, acc_rl[j]);
                            }
                        }
                        if (bc + CH < nb) __syncthreads();
                    }
                    float run[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        run[j] = acc_rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, acc_rh[j], 2) : acc_rl[j]);
                    if (!(NARROW && tig >= 2)) {
                        if (ec0 < nc) {
                            part[warp][ec0][gid] = run[0];
                            part[warp][ec0][gid + 8] = run[2];
                        }
                        if (ec1 < nc) {
                            part[warp][ec1][gid] = run[1];
                            part[warp][ec1][gid + 8] = run[3];
                        }
                    }
                };
                if (k2 <= 4) {
                    if (nc <= 4) eval_chunk(Exl3IntTag<1>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<1>{}, Exl3BoolTag<false>{});
                } else if (k2 <= 10) {
                    if (nc <= 4) eval_chunk(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
                } else {
                    if (nc <= 4) eval_chunk(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
                }
                __syncthreads();
                if (tid < 16 * nc) {
                    const int c = tid >> 4, o = tid & 15;
                    float v = part[0][c][o];
#pragma unroll
                    for (int w = 1; w < WPB; ++w) v += part[w][c][o];
                    out_e[(size_t) c * a.n_out + 16 * band + o] = v;
                }
                if (e + 8 < e1 || g + (int) gridDim.y < ng) __syncthreads();
            }
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
