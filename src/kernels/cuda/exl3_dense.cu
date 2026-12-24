// src/kernels/cuda/exl3_dense.cu - Dense EXL3 decode GEMV (`exl3_dense_gemv`), row-selective EXL3->MXFP8
// conversion (`exl3_dequant_rows_to_mx8`), and FP32->FP16 prompt activation helper (`exl3_f32_to_f16`).
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include "exl3_common.cuh"
#include "exl3_dequant.cuh"
#include "exl3_in_out.cuh"
#include "exl3_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kMaxDenseSlices = 4;
constexpr int kMaxChunkCols = 8;

size_t al256(size_t n) { return (n + 255) & ~(size_t) 255; }

struct Exl3DenseParams {
    const uint32_t* w[kMaxDenseSlices];
    const __half* suh[kMaxDenseSlices];
    const __half* svh[kMaxDenseSlices];
    ActRef act[kMaxDenseSlices];
    int k2[kMaxDenseSlices];
    int bands[kMaxDenseSlices];
    int row_off[kMaxDenseSlices];
    int n_out[kMaxDenseSlices];
    int n_slices;
    int n_in;
    int n_out_total;
};

__device__ __forceinline__ uint4 dense_ld_cs_u4(const uint4* p) {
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

__global__ void exl3_dense_in_multi_kernel(const float* __restrict__ x, Exl3DenseParams p) {
    __shared__ float sm[kHad];
    const int tx = (int) threadIdx.x;
    const int blk = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int s = (int) blockIdx.z;
    const int col = blk * kHad + tx;
    const float v = fwht128(x[(size_t) row * p.n_in + col] * __half2float(__ldg(p.suh[s] + col)), sm, tx);
    split128(v, sm, p.act[s], (size_t) row, p.n_in, blk, (unsigned) tx);
}

__global__ void exl3_dense_out_multi_kernel(const float* __restrict__ y_in, float* __restrict__ y_out, int ld_out,
                                            Exl3DenseParams p) {
    __shared__ float sm[kHad];
    const int tx = (int) threadIdx.x;
    const int blk = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int r = blk * kHad + tx;
    int s = 0;
    while (s + 1 < p.n_slices && r >= p.row_off[s] + p.n_out[s]) ++s;
    const int r_loc = r - p.row_off[s];
    const float v = fwht128(y_in[(size_t) row * p.n_out_total + r], sm, tx);
    y_out[(size_t) row * ld_out + r] = v * __half2float(__ldg(p.svh[s] + r_loc));
}

template<int WPB, int B_CHUNK, int MIN_BLKS>
__global__ void __launch_bounds__(32 * WPB, MIN_BLKS)
exl3_dense_1band_smem_multi_kernel(Exl3DenseParams p, float* __restrict__ y_in, int ncols) {
    extern __shared__ uint4 sm4[];
    __shared__ float part[WPB][8][16];
    uint32_t* sm32 = reinterpret_cast<uint32_t*>(sm4);
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band_global = (int) blockIdx.x;

    int s_idx = 0;
    int band = band_global;
    while (s_idx + 1 < p.n_slices && band >= p.bands[s_idx]) {
        band -= p.bands[s_idx];
        ++s_idx;
    }

    const int k2 = p.k2[s_idx];
    const int kt_n = p.n_in / 16, nb = p.n_in / kHad;
    const int W = 4 * k2;
    const uint4* base4 = reinterpret_cast<const uint4*>(p.w[s_idx] + (size_t) band * (size_t) kt_n * (size_t) W);
    const ActRef& x = p.act[s_idx];

    auto run = [&](auto tag_k, auto tag_n) {
        constexpr int KIND = decltype(tag_k)::value;
        constexpr bool NARROW = decltype(tag_n)::value;
        using LW = Mul1LaneWin<KIND>;
        const LW lw(lane, k2);
        const int gid = lane >> 2, tig = lane & 3;
        const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
        const size_t xrow = (size_t) min(eb, ncols - 1) * (size_t) p.n_in;
        const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
        const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
        const float* __restrict__ inv0 = x.inv + (size_t) min(ec0, ncols - 1) * (size_t) nb;
        const float* __restrict__ inv1 = x.inv + (size_t) min(ec1, ncols - 1) * (size_t) nb;

        float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
        for (int bc = 0; bc < nb; bc += B_CHUNK) {
            const int cnt = min(B_CHUNK, nb - bc);
            const size_t cu4 = (size_t) cnt * 8 * (size_t) k2;
            const uint4* src4 = base4 + (size_t) bc * 8 * (size_t) k2;
            for (size_t idx = tid; idx < cu4; idx += 32 * WPB) sm4[idx] = dense_ld_cs_u4(src4 + idx);
            __syncthreads();
            for (int bi = warp; bi < cnt; bi += WPB) {
                const int b = bc + bi;
                const uint32_t* tb = sm32 + (size_t) (8 * bi) * (size_t) W;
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
                    uint32_t ww[LW::NW];
                    const uint32_t* stp = tb + (size_t) i * (size_t) W;
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) ww[j] = stp[lw.idx[j]];
                    lw.states(ww, st);
                    tile_frag<0, 0>(st, a4);
                    mma16816(dh, a4, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                    if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
                }
            }
            if (bc + B_CHUNK < nb) __syncthreads();
        }
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            r[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        if (!(NARROW && tig >= 2)) {
            if (ec0 < ncols) {
                part[warp][ec0][gid] = r[0];
                part[warp][ec0][gid + 8] = r[2];
            }
            if (ec1 < ncols) {
                part[warp][ec1][gid] = r[1];
                part[warp][ec1][gid + 8] = r[3];
            }
        }
        __syncthreads();
        if (tid < 16 * ncols) {
            const int c = tid >> 4, o = tid & 15;
            float v = part[0][c][o];
#pragma unroll
            for (int wi = 1; wi < WPB; ++wi) v += part[wi][c][o];
            y_in[(size_t) c * p.n_out_total + 16 * band_global + o] = v;
        }
    };

    if (k2 <= 4) {
        if (ncols <= 4) run(Exl3IntTag<1>{}, Exl3BoolTag<true>{});
        else run(Exl3IntTag<1>{}, Exl3BoolTag<false>{});
    } else if (k2 <= 10) {
        if (ncols <= 4) run(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
        else run(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
    } else {
        if (ncols <= 4) run(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
        else run(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
    }
}

template<int WPB, int B_CHUNK, int MIN_BLKS>
void ensure_smem(int smem_bytes) {
    static std::atomic<uint64_t> done{0};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && (done.load(std::memory_order_acquire) & (1ull << dev))) return;
    if (smem_bytes > 48 * 1024) {
        (void) cudaFuncSetAttribute((const void*) exl3_dense_1band_smem_multi_kernel<WPB, B_CHUNK, MIN_BLKS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    if (dev >= 0 && dev < 64) done.fetch_or(1ull << dev, std::memory_order_release);
}

// Quantize one 32-value block `v` held across 32 warp lanes into 4 bytes of E4M3 codes and 1 UE8M0 exponent.
// Matches `tools/convert/checkpoint_mistral5.py:mxfp8_scaled(..., scales=None)` bit-for-bit.
__device__ __forceinline__ void quantize_mx32_warp(float v, uint8_t& exp_u8, uint8_t& code_u8) {
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const uint32_t au = __float_as_uint(amax);
    const int exp = (int) (au >> 23);
    const uint32_t mant = au & 0x7fffffu;
    int e = exp > 0 ? (exp - 135 + (mant > 0x600000u ? 1 : 0)) : -127;
    e = max(-127, min(127, e));
    exp_u8 = (uint8_t) (e + 127);
    float w = ldexpf(v, -e);
    w = fminf(448.f, fmaxf(-448.f, w));
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(w, __NV_SATFINITE, __NV_E4M3);
    code_u8 = (uint8_t) (q == 0x80u ? 0u : q);
}

// Chunked MXFP8 encoder from row-major FP16 `[cr, n_in]` covering global rows `[row0, row0 + cr)`.
// Grid: (n_rows, n_in / 128), Block: 128 (4 warps of 32 = 4 sub-blocks per 128-wide MXFP8 block).
__global__ void gather_f16_rows_to_mx8_kernel(const __half* __restrict__ src_f16, const int32_t* __restrict__ row_ids,
                                              int64_t row0, int64_t cr, int64_t n_in, uint8_t* __restrict__ dst_mx8) {
    const int64_t out_r = (int64_t) blockIdx.x;
    const int64_t id = (int64_t) row_ids[out_r];
    if (id < row0 || id >= row0 + cr) return;
    const int blk = (int) blockIdx.y;
    const int tx = (int) threadIdx.x;
    const int g = tx >> 5, lane = tx & 31;
    const int64_t col = (int64_t) blk * 128 + tx;
    const float v = __half2float(src_f16[(id - row0) * n_in + col]);
    uint8_t exp_u8 = 0, code_u8 = 0;
    quantize_mx32_warp(v, exp_u8, code_u8);
    const size_t mb = (size_t) (n_in / 128) * 132;
    uint8_t* dst_blk = dst_mx8 + (size_t) out_r * mb + (size_t) blk * 132;
    if (lane == 0) dst_blk[g] = exp_u8;
    dst_blk[4 + tx] = code_u8;
}

// Direct zero-scratch row-selective EXL3->MXFP8 kernel for small `n_rows` updates (`draft_ctx`):
// decodes ONLY the 128x128 Hadamard tile containing each requested row `row_ids[blockIdx.x]`.
template<int K2>
__global__ void __launch_bounds__(kDqT)
exl3_gather_rows_mx8_direct_kernel(const uint32_t* __restrict__ w, const __half* __restrict__ suh,
                                   const __half* __restrict__ svh, int n_in, const int32_t* __restrict__ row_ids,
                                   uint8_t* __restrict__ dst_mx8) {
    extern __shared__ float sm[];
    const int64_t out_r = (int64_t) blockIdx.x;
    const int id = row_ids[out_r];
    const int nb = id / kHad, r_want = id & (kHad - 1);
    const int kb = (int) blockIdx.y;
    const int t = (int) threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = n_in / 16;

    {
        const int r0 = (lane & 3) * 2;
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7, n8 = j >> 3;
            const uint32_t* tp = w + band_words<K2, 0>(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * tile_stride<K2, 0>();
            uint32_t st[8];
            states8<K2, 0>(tp, lane, st);
            float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = mul1(st[2 * i]), c = mul1(st[2 * i + 1]);
                float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                e[0] = a + c;
                e[1] = a - c;
            }
        }
    }
    __syncthreads();
    {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
        }
    }
    __syncthreads();
    {
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();

    float* row_sm = sm + (size_t) kHad * kDqRow;
    const float sv = __half2float(__ldg(svh + id));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
        if (j == (r_want & 7)) {
            float v[16];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                v[m] = sm[(8 * m + j) * kDqRow + k];
                v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
            }
            dq_bfly<8>(v);
            dq_bfly<8>(v + 8);
            const int m = (r_want & 63) >> 3;
            const float val = (r_want < kDqHalf ? (v[m] + v[8 + m]) : (v[m] - v[8 + m])) *
                              0.0078125f * __half2float(__ldg(suh + kb * kHad + k)) * sv;
            // Match fp16 rounding before MXFP8 quantization identically to `exl3_dequant_stage` -> `gather_f16`.
            row_sm[k] = __half2float(__float2half(val));
        }
    }
    __syncthreads();
    if (t < kHad) {
        const int g = t >> 5, lane_g = t & 31;
        uint8_t exp_u8 = 0, code_u8 = 0;
        quantize_mx32_warp(row_sm[t], exp_u8, code_u8);
        const size_t mb = (size_t) (n_in / 128) * 132;
        uint8_t* dst_blk = dst_mx8 + (size_t) out_r * mb + (size_t) kb * 132;
        if (lane_g == 0) dst_blk[g] = exp_u8;
        dst_blk[4 + t] = code_u8;
    }
}

template<int K2>
void launch_gather_direct(const void* trellis, const void* suh, const void* svh, int n_in, const int32_t* row_ids,
                          int64_t n_rows, uint8_t* dst_mx8, cudaStream_t s) {
    constexpr size_t kSmemBytes = kDqSmem + kHad * sizeof(float);
    static std::atomic<uint64_t> done{0};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !(done.load(std::memory_order_acquire) & (1ull << dev))) {
        (void) cudaFuncSetAttribute((const void*) exl3_gather_rows_mx8_direct_kernel<K2>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemBytes);
        done.fetch_or(1ull << dev, std::memory_order_release);
    }
    exl3_gather_rows_mx8_direct_kernel<K2><<<dim3((unsigned) n_rows, (unsigned) (n_in / kHad)), kDqT, kSmemBytes, s>>>(
        (const uint32_t*) trellis, (const __half*) suh, (const __half*) svh, n_in, row_ids, dst_mx8);
}

__global__ void exl3_f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half_as_ushort(__float2half(src[i]));
}

}  // namespace

size_t exl3_dense_scratch_bytes(int64_t n_in, int64_t n_out_total, int max_ncols, int max_slices) {
    const int nc = std::clamp(max_ncols, 1, kMaxChunkCols);
    const int ns = std::clamp(max_slices, 1, kMaxDenseSlices);
    const size_t act_one = al256((size_t) nc * (size_t) n_in * sizeof(__half)) * 2 +
                           al256((size_t) nc * (size_t) (n_in / kHad) * sizeof(float));
    const size_t y_in = al256((size_t) nc * (size_t) n_out_total * sizeof(float));
    return (size_t) ns * act_one + y_in;
}

void exl3_dense_gemv(int n_in, int n_slices, const Exl3DenseSlice* slices, const float* x, float* y, int ld_out,
                     int ncols, void* scratch, void* stream) {
    if (ncols <= 0 || n_slices <= 0) return;
    if (n_slices > kMaxDenseSlices || n_in <= 0 || n_in % kHad != 0 || !slices || !x || !y || !scratch) {
        basalt::log::error("basalt", "exl3_dense_gemv: invalid args (n_in=%d n_slices=%d ncols=%d)", n_in, n_slices,
                           ncols);
        std::exit(1);
    }

    Exl3DenseParams p{};
    p.n_slices = n_slices;
    p.n_in = n_in;
    int max_k2 = 0, bands_tot = 0, out_tot = 0;
    for (int s = 0; s < n_slices; ++s) {
        if (!cpu::exl3_supported(slices[s].type) || slices[s].n_out <= 0 || slices[s].n_out % kHad != 0) {
            basalt::log::error("basalt", "exl3_dense_gemv: unsupported slice %d type %d n_out %d", s, slices[s].type,
                               slices[s].n_out);
            std::exit(1);
        }
        const int k2 = cpu::exl3_k2(slices[s].type);
        max_k2 = std::max(max_k2, k2);
        p.w[s] = (const uint32_t*) slices[s].trellis;
        p.suh[s] = (const __half*) slices[s].suh;
        p.svh[s] = (const __half*) slices[s].svh;
        p.k2[s] = k2;
        p.bands[s] = slices[s].n_out / 16;
        p.row_off[s] = out_tot;
        p.n_out[s] = slices[s].n_out;
        bands_tot += p.bands[s];
        out_tot += slices[s].n_out;
    }
    p.n_out_total = out_tot;

    const cudaStream_t s = (cudaStream_t) stream;
    const int nb = n_in / kHad;
    for (int c0 = 0; c0 < ncols; c0 += kMaxChunkCols) {
        const int nc = std::min(kMaxChunkCols, ncols - c0);
        uint8_t* sp = (uint8_t*) scratch;
        for (int si = 0; si < n_slices; ++si) {
            p.act[si].hi = (__half*) sp;
            sp += al256((size_t) nc * (size_t) n_in * sizeof(__half));
            p.act[si].lo = (__half*) sp;
            sp += al256((size_t) nc * (size_t) n_in * sizeof(__half));
            p.act[si].inv = (float*) sp;
            sp += al256((size_t) nc * (size_t) nb * sizeof(float));
        }
        float* y_in = (float*) sp;
        const float* xc = x + (size_t) c0 * (size_t) n_in;
        float* yc = y + (size_t) c0 * (size_t) ld_out;

        exl3_dense_in_multi_kernel<<<dim3((unsigned) nb, (unsigned) nc, (unsigned) n_slices), kHad, 0, s>>>(xc, p);

        if (nb <= 6) {
            const int sm = std::min(nb, 6) * 8 * max_k2 * 16;
            exl3_dense_1band_smem_multi_kernel<4, 6, 4><<<dim3((unsigned) bands_tot), 32 * 4, sm, s>>>(p, y_in, nc);
        } else if (max_k2 <= 14) {
            const int cnt = std::min(nb, 16);
            const int sm = cnt * 8 * max_k2 * 16;
            ensure_smem<8, 16, 2>(sm);
            exl3_dense_1band_smem_multi_kernel<8, 16, 2><<<dim3((unsigned) bands_tot), 32 * 8, sm, s>>>(p, y_in, nc);
        } else {
            const int cnt = std::min(nb, 12);
            const int sm = cnt * 8 * max_k2 * 16;
            ensure_smem<8, 12, 2>(sm);
            exl3_dense_1band_smem_multi_kernel<8, 12, 2><<<dim3((unsigned) bands_tot), 32 * 8, sm, s>>>(p, y_in, nc);
        }

        exl3_dense_out_multi_kernel<<<dim3((unsigned) (out_tot / kHad), (unsigned) nc), kHad, 0, s>>>(y_in, yc, ld_out,
                                                                                                      p);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "exl3_dense_gemv failed: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void exl3_dequant_rows_to_mx8(int type, const void* trellis, const void* suh, const void* svh, int64_t n_in,
                              int64_t n_out, const int32_t* row_ids, int64_t n_rows, uint8_t* dst_mx8,
                              uint16_t* tmp_f16, int64_t chunk_rows, void* stream) {
    if (n_rows <= 0) return;
    if (!cpu::exl3_supported(type) || n_in <= 0 || n_out <= 0 || n_in % kHad != 0 || n_out % kHad != 0) {
        basalt::log::error("basalt", "exl3_dequant_rows_to_mx8: invalid type %d or shape %lld x %lld", type,
                           (long long) n_in, (long long) n_out);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int k2 = cpu::exl3_k2(type);
    if (!tmp_f16) {
        switch (k2) {
            case 4: launch_gather_direct<4>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 5: launch_gather_direct<5>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 6: launch_gather_direct<6>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 7: launch_gather_direct<7>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 8: launch_gather_direct<8>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 10: launch_gather_direct<10>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 12: launch_gather_direct<12>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 14: launch_gather_direct<14>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            case 16: launch_gather_direct<16>(trellis, suh, svh, (int) n_in, row_ids, n_rows, dst_mx8, s); break;
            default:
                basalt::log::error("basalt", "exl3_dequant_rows_to_mx8: unsupported k2=%d", k2);
                std::exit(1);
        }
        return;
    }

    const int64_t step = std::max<int64_t>(kHad, (chunk_rows / kHad) * kHad);
    for (int64_t r0 = 0; r0 < n_out; r0 += step) {
        const int64_t cr = std::min(step, n_out - r0);
        const uint32_t* w_chunk =
            (const uint32_t*) trellis + (size_t) (r0 / 16) * (size_t) (n_in / 16) * (size_t) (4 * k2);
        const __half* sv_chunk = (const __half*) svh + r0;
        exl3_dequant_slice_f16(type, n_in, cr, w_chunk, suh, sv_chunk, tmp_f16, stream);
        gather_f16_rows_to_mx8_kernel<<<dim3((unsigned) n_rows, (unsigned) (n_in / kHad)), kHad, 0, s>>>(
            (const __half*) tmp_f16, row_ids, r0, cr, n_in, dst_mx8);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "exl3_dequant_rows_to_mx8 failed: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void exl3_f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned blk = 256;
    const unsigned grid = (unsigned) ((n + blk - 1) / blk);
    exl3_f32_to_f16_kernel<<<grid, blk, 0, (cudaStream_t) stream>>>(src, dst, n);
}

}  // namespace basalt::kernels
