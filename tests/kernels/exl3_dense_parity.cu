// tests/kernels/exl3_dense_parity.cu - Unit parity tests for dense EXL3 GEMV (`exl3_dense_gemv`, single and
// multi-slice, arbitrary ncols & ld_out) and row-selective EXL3->MXFP8 conversion (`exl3_dequant_rows_to_mx8`).
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

#define CHECK(x)                                                               \
    do {                                                                       \
        cudaError_t err_ = (x);                                                \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err_));                  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

uint8_t fp8_e4m3_ref(float v) {
    if (!std::isfinite(v)) return 0x7eu;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7fffffffu;
    if (au < 0x3c800000u) {
        const float mag = std::fabs(v);
        const int sc = (int) std::nearbyintf(mag * 512.0f);
        if (sc == 0) return 0;
        return (uint8_t) (sign | (uint8_t) sc);
    }
    const uint32_t clamped = std::min(au, 0x43e00000u);
    const uint32_t l = (clamped >> 20) & 1u;
    const uint32_t t = clamped - 0x3bf80001u + l;
    return (uint8_t) (sign | (uint8_t) (t >> 20));
}

void cpu_mxfp8_row(const std::vector<float>& row, uint8_t* dst) {
    const int n = (int) row.size();
    for (int blk = 0; blk < n / 128; ++blk) {
        uint8_t* b = dst + (size_t) blk * 132;
        for (int g = 0; g < 4; ++g) {
            float amax = 0.f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[(size_t) blk * 128 + g * 32 + i]));
            uint32_t au;
            std::memcpy(&au, &amax, 4);
            int exp = (int) (au >> 23);
            uint32_t mant = au & 0x7fffffu;
            int e = exp > 0 ? (exp - 135 + (mant > 0x600000u ? 1 : 0)) : -127;
            e = std::max(-127, std::min(127, e));
            b[g] = (uint8_t) (e + 127);
            for (int i = 0; i < 32; ++i) {
                float w = std::ldexp(row[(size_t) blk * 128 + g * 32 + i], -e);
                w = std::max(-448.f, std::min(448.f, w));
                b[4 + g * 32 + i] = fp8_e4m3_ref(w);
            }
        }
    }
}

struct HostSlice {
    int type, n_in, n_out;
    uint8_t* d_blob = nullptr;
    const void* d_trellis = nullptr;
    const void* d_suh = nullptr;
    const void* d_svh = nullptr;
    std::vector<float> w_f32;
};

HostSlice make_slice(int k2, int n_in, int n_out, std::mt19937& rng, cudaStream_t s) {
    HostSlice hs{K::cpu::kExl3TypeBase + k2, n_in, n_out};
    const size_t mb = K::cpu::exl3_matrix_bytes(hs.type, n_in, n_out);
    const size_t tb = mb + (size_t) (n_in + n_out) * 2;
    std::vector<uint8_t> hb(tb);
    for (size_t i = 0; i < mb; ++i) hb[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> sd(-0.2f, 0.2f);
    uint16_t* vec = reinterpret_cast<uint16_t*>(hb.data() + mb);
    for (int i = 0; i < n_in + n_out; ++i) vec[i] = __half_as_ushort(__float2half(sd(rng)));

    cudaMalloc(&hs.d_blob, tb);
    cudaMemcpy(hs.d_blob, hb.data(), tb, cudaMemcpyHostToDevice);
    hs.d_trellis = hs.d_blob;
    hs.d_suh = hs.d_blob + mb;
    hs.d_svh = hs.d_blob + mb + (size_t) n_in * 2;

    uint16_t* d_f16 = nullptr;
    cudaMalloc(&d_f16, (size_t) n_out * n_in * 2);
    K::exl3_dequant_slice_f16(hs.type, n_in, n_out, hs.d_trellis, hs.d_suh, hs.d_svh, d_f16, s);
    cudaStreamSynchronize(s);
    std::vector<uint16_t> hf16((size_t) n_out * n_in);
    cudaMemcpy(hf16.data(), d_f16, hf16.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_f16);
    hs.w_f32.resize(hf16.size());
    for (size_t i = 0; i < hf16.size(); ++i) hs.w_f32[i] = __half2float(__ushort_as_half(hf16[i]));
    return hs;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    std::mt19937 rng(123);
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // 1. Single-slice dense GEMV across bitwidths and column counts (including > 8 and padded ld_out).
    for (int k2 : {6, 10, 12, 14, 16}) {
        const int n_in = (k2 == 6) ? 768 : 3072, n_out = 512;
        HostSlice hs = make_slice(k2, n_in, n_out, rng, s);
        K::Exl3DenseSlice sl{hs.d_trellis, hs.d_suh, hs.d_svh, hs.type, n_out};
        for (int ncols : {1, 4, 6, 9}) {
            const int ld_out = n_out + 64;
            std::vector<float> hx((size_t) ncols * n_in);
            std::normal_distribution<float> nd(0.f, 0.5f);
            for (float& v : hx) v = nd(rng);
            float *dx = nullptr, *dy = nullptr;
            void* scr = nullptr;
            CHECK(cudaMalloc(&dx, hx.size() * 4));
            CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CHECK(cudaMalloc(&dy, (size_t) ncols * ld_out * 4));
            CHECK(cudaMemset(dy, 0, (size_t) ncols * ld_out * 4));
            CHECK(cudaMalloc(&scr, K::exl3_dense_scratch_bytes(n_in, n_out, std::min(ncols, 8), 1)));
            K::exl3_dense_gemv(n_in, 1, &sl, dx, dy, ld_out, ncols, scr, s);
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> got((size_t) ncols * ld_out);
            CHECK(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
            double d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
            for (int c = 0; c < ncols; ++c) {
                for (int r = 0; r < n_out; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < n_in; ++k) acc += (double) hs.w_f32[(size_t) r * n_in + k] * hx[(size_t) c * n_in + k];
                    const double gv = got[(size_t) c * ld_out + r];
                    d2 += (gv - acc) * (gv - acc);
                    r2 += acc * acc;
                    g2 += gv * gv;
                    dot += gv * acc;
                }
            }
            const double cosv = dot / (std::sqrt(r2 * g2) + 1e-18);
            const double rel = std::sqrt(d2 / (r2 + 1e-18));
            std::printf("single k2=%2d n_in=%4d ncols=%d: cos=%.7f rel=%.2e\n", k2, n_in, ncols, cosv, rel);
            if (!(cosv > 0.99999 && rel < 2e-3)) return 1;
            cudaFree(dx);
            cudaFree(dy);
            cudaFree(scr);
        }
        cudaFree(hs.d_blob);
    }

    // 2. Multi-slice (4 mixed-bitrate slices sharing input x).
    {
        const int n_in = 3072;
        const int outs[4] = {256, 512, 256, 128};
        const int k2s[4] = {10, 12, 10, 14};
        std::vector<HostSlice> hs;
        std::vector<K::Exl3DenseSlice> sl;
        int n_out_tot = 0;
        for (int i = 0; i < 4; ++i) {
            hs.push_back(make_slice(k2s[i], n_in, outs[i], rng, s));
            sl.push_back({hs.back().d_trellis, hs.back().d_suh, hs.back().d_svh, hs.back().type, outs[i]});
            n_out_tot += outs[i];
        }
        for (int ncols : {1, 6}) {
            std::vector<float> hx((size_t) ncols * n_in);
            std::normal_distribution<float> nd(0.f, 0.5f);
            for (float& v : hx) v = nd(rng);
            float *dx = nullptr, *dy = nullptr;
            void* scr = nullptr;
            CHECK(cudaMalloc(&dx, hx.size() * 4));
            CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CHECK(cudaMalloc(&dy, (size_t) ncols * n_out_tot * 4));
            CHECK(cudaMalloc(&scr, K::exl3_dense_scratch_bytes(n_in, n_out_tot, 8, 4)));
            K::exl3_dense_gemv(n_in, 4, sl.data(), dx, dy, n_out_tot, ncols, scr, s);
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> got((size_t) ncols * n_out_tot);
            CHECK(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
            double d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
            for (int c = 0; c < ncols; ++c) {
                int roff = 0;
                for (int si = 0; si < 4; ++si) {
                    for (int r = 0; r < outs[si]; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < n_in; ++k)
                            acc += (double) hs[si].w_f32[(size_t) r * n_in + k] * hx[(size_t) c * n_in + k];
                        const double gv = got[(size_t) c * n_out_tot + roff + r];
                        d2 += (gv - acc) * (gv - acc);
                        r2 += acc * acc;
                        g2 += gv * gv;
                        dot += gv * acc;
                    }
                    roff += outs[si];
                }
            }
            const double cosv = dot / (std::sqrt(r2 * g2) + 1e-18);
            const double rel = std::sqrt(d2 / (r2 + 1e-18));
            std::printf("multi4 ncols=%d: cos=%.7f rel=%.2e\n", ncols, cosv, rel);
            if (!(cosv > 0.99999 && rel < 2e-3)) return 1;
            cudaFree(dx);
            cudaFree(dy);
            cudaFree(scr);
        }
        for (auto& h : hs) cudaFree(h.d_blob);
    }

    // 3. Row-selective EXL3 -> MXFP8 parity (both chunked startup path and direct draft_ctx path).
    for (int k2 : {12, 16}) {
        const int n_in = 3072, n_out = 512;
        HostSlice hs = make_slice(k2, n_in, n_out, rng, s);
        std::vector<int32_t> rids = {0, 17, 127, 128, 255, 311, 511};
        const size_t mb = K::native_mmvq_weight_bytes(46, n_in, 1);
        std::vector<uint8_t> ref_mx(rids.size() * mb);
        for (size_t i = 0; i < rids.size(); ++i) {
            std::vector<float> r(hs.w_f32.begin() + (size_t) rids[i] * n_in,
                                 hs.w_f32.begin() + (size_t) (rids[i] + 1) * n_in);
            cpu_mxfp8_row(r, ref_mx.data() + i * mb);
        }
        int32_t* d_ids = nullptr;
        uint8_t *d_mx_c = nullptr, *d_mx_d = nullptr;
        uint16_t* d_tmp = nullptr;
        CHECK(cudaMalloc(&d_ids, rids.size() * 4));
        CHECK(cudaMemcpy(d_ids, rids.data(), rids.size() * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMalloc(&d_mx_c, rids.size() * mb));
        CHECK(cudaMalloc(&d_mx_d, rids.size() * mb));
        CHECK(cudaMalloc(&d_tmp, (size_t) 256 * n_in * 2));
        K::exl3_dequant_rows_to_mx8(hs.type, hs.d_trellis, hs.d_suh, hs.d_svh, n_in, n_out, d_ids, (int64_t) rids.size(),
                                    d_mx_c, d_tmp, 256, s);
        K::exl3_dequant_rows_to_mx8(hs.type, hs.d_trellis, hs.d_suh, hs.d_svh, n_in, n_out, d_ids, (int64_t) rids.size(),
                                    d_mx_d, nullptr, 128, s);
        CHECK(cudaStreamSynchronize(s));
        std::vector<uint8_t> hc(ref_mx.size()), hd(ref_mx.size());
        CHECK(cudaMemcpy(hc.data(), d_mx_c, hc.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hd.data(), d_mx_d, hd.size(), cudaMemcpyDeviceToHost));
        int diff_c = 0, diff_d = 0;
        for (size_t i = 0; i < ref_mx.size(); ++i) {
            if (hc[i] != ref_mx[i]) ++diff_c;
            if (hd[i] != ref_mx[i]) ++diff_d;
        }
        std::printf("rows_to_mx8 k2=%d: diff_chunk=%d diff_direct=%d / %zu bytes\n", k2, diff_c, diff_d, ref_mx.size());
        if (diff_c != 0 || diff_d != 0) return 1;
        cudaFree(d_ids);
        cudaFree(d_mx_c);
        cudaFree(d_mx_d);
        cudaFree(d_tmp);
        cudaFree(hs.d_blob);
    }

    cudaStreamDestroy(s);
    std::printf("PASS\n");
    return 0;
}
