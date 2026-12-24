#include "mistral5_exl3_fixture.hpp"
#include "basalt/kernels/exl3_kernels.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdlib>

namespace k = basalt::kernels;
using namespace gateless;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
static T* device(size_t count, const T* source = nullptr) {
    T* p = nullptr;
    check(cudaMalloc(&p, count * sizeof(T)));
    if (source) check(cudaMemcpy(p, source, count * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    std::mt19937 rng(579);
    std::vector<Expert> experts;
    unsigned long long ptr[n];
    int32_t start[n + 1] = {}, ids[n], groups = n;
    uint32_t vec[n], down[n];
    k::Exl3RateBucket up[n], dn[n];
    std::vector<float> x(n * d), out(n * d);
    for (int i = 0; i < n; ++i) {
        const auto& e = experts.emplace_back(i, rng);
        ptr[i] = (unsigned long long) device(e.blob.size(), e.blob.data());
        vec[i] = e.vec;
        down[i] = e.down;
        start[i + 1] = i + 1;
        ids[i] = i;
        up[i] = {e.u, i, 1, 0};
        dn[i] = {e.v, i, 1, 0};
        std::copy(e.x.begin(), e.x.end(), x.begin() + i * d);
    }
    auto* y = device<float>(out.size());
    auto* index = device(n, ids);
    auto* scratch = device<uint8_t>(k::exl3_expert_gateless_scratch_bytes(n, d, f));
    k::exl3_expert_grouped_gateless_v8(d, f, device(n, ptr), device(n + 1, start), device(1, &groups),
        index, index, device(n, vec), device(n, down), index, up, n, index, dn, n, n,
        device(x.size(), x.data()), scratch, y, nullptr, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    auto* weights = device<uint16_t>(d * f);
    std::vector<uint16_t> host(d * f);
    for (int i = 0; i < n; ++i) {
        const auto& e = experts[i];
        if (!e.check(out.data() + i * d, 0.0001f)) return 1;
        for (bool second : {false, true}) {
            const int in = second ? f : d, rows = second ? d : f;
            const size_t suh = e.vec + (second ? 2 * (d + f) : 0);
            const void* blob = (const void*) ptr[i];
            k::exl3_dequant_mat_f16_multi(second ? e.v : e.u, in, rows, second ? e.down : 0, suh, suh + 2 * in,
                                         &blob, &weights, 1, nullptr);
            check(cudaMemcpy(host.data(), weights, host.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<double> basis(in), reference(rows);
            basis[in / 2 + i] = 1;
            e.apply(second, basis.data(), reference.data());
            for (int j = 0; j < rows; ++j) {
                const float got = k::f32_from_f16(host[j * in + in / 2 + i]);
                if (!std::isfinite(got) || std::abs(got - reference[j]) > 1e-6 + 0.0006 * std::abs(reference[j])) return 2;
            }
        }
    }
    // A replay with a missing home, an empty group and a repeated expert. Keep every group's original index.
    namespace m = basalt::models::mistral5;
    unsigned long long ptr_all[n];
    std::copy(ptr, ptr + n, ptr_all);
    ptr[1] = 0;
    int32_t route[n] = {4, 1, 0, 4, 2};
    auto* tab = device(n, ptr);
    auto* local = device<int32_t>(n);
    auto* bounds = device<int32_t>(n + 1);
    auto* tok = device<int32_t>(n);
    auto* dst = device<int32_t>(n);
    m::local_expert_ids(device(n, route), tab, local, n, nullptr);
    k::moe_sort(local, n, 1, n, device<uint8_t>(k::moe_sort_scratch(n, n)), bounds, tok, dst, device<int32_t>(n), nullptr);
    for (int i = 0; i < n; ++i) std::copy(experts[route[i]].x.begin(), experts[route[i]].x.end(), x.begin() + i * d);
    check(cudaMemset(y, 0, out.size() * sizeof(float)));
    k::exl3_expert_grouped_gateless_v8(d, f, tab, bounds, device(1, &groups), dst, tok, device(n, vec),
        device(n, down), index, up, n, index, dn, n, n, device(x.size(), x.data()), scratch, y, nullptr, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (route[i] == 1) {
            for (int j = 0; j < d; ++j) if (out[i * d + j] != 0) return 3;
        } else if (!experts[route[i]].check(out.data() + i * d, 0.0001f)) return 4;
    }
    auto* half = device<uint16_t>(x.size());
    auto* input = device(x.size(), x.data());
    std::vector<uint16_t> converted(x.size());
    for (bool gather : {true, false}) {
        m::expert_half(input, gather ? device(n, route) : nullptr, half, n, d, cap, nullptr);
        check(cudaMemcpy(converted.data(), half, converted.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n * d; ++i) {
            const float a = std::max(0.f, cap * std::tanh(x[i] / cap));
            const float ref = gather ? x[route[i / d] * d + i % d] : a * a;
            if (std::abs(k::f32_from_f16(converted[i]) - ref) > 0.0005f) return 5;
        }
    }
    m::expert_scatter(input, device(n, ids), y, n, d, nullptr);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (out != x) return 6;

    // Compacted device-descriptor grouped dispatch parity (all rates + missing home + repeated experts).
    std::vector<k::Exl3GatelessDesc> descs_h(n);
    for (int i = 0; i < n; ++i) descs_h[i] = k::exl3_gateless_desc(experts[i].u, experts[i].v, d, f);
    auto* descs_d = device(n, descs_h.data());

    // 1) All on card, mixed rates (k2 in 4..8 -> KIND=1 and KIND=2), check against scalar ref.
    for (int i = 0; i < n; ++i) std::copy(experts[i].x.begin(), experts[i].x.end(), x.begin() + i * d);
    auto* tab_all = device(n, ptr_all);
    auto* route_all = device(n, ids);
    auto* d_ptr = device<unsigned long long>(n);
    auto* d_ng = device<int32_t>(1);
    auto* d_x = device(x.size(), x.data());
    check(cudaMemset(y, 0, out.size() * sizeof(float)));
    k::moe_plan(route_all, n, 1, n, tab_all, d_ptr, bounds, d_ng, dst, tok, nullptr);
    k::exl3_expert_grouped_gateless_v8_dev(d, f, descs_d, route_all, d_ptr, bounds, d_ng, dst, tok, n, n, d_x, scratch, y,
                                           nullptr, 0, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (!experts[i].check(out.data() + i * d, 0.0001f)) return 7;

    // 2) Missing home (ptr[1] == 0) + repeated expert (route = {4, 1, 0, 4, 2}).
    auto* d_route = device(n, route);
    auto* d_tab_miss = device(n, ptr);
    for (int i = 0; i < n; ++i) std::copy(experts[route[i]].x.begin(), experts[route[i]].x.end(), x.begin() + i * d);
    check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemset(y, 0, out.size() * sizeof(float)));
    k::moe_plan(d_route, n, 1, n, d_tab_miss, d_ptr, bounds, d_ng, dst, tok, nullptr);
    k::exl3_expert_grouped_gateless_v8_dev(d, f, descs_d, d_route, d_ptr, bounds, d_ng, dst, tok, n, n, d_x, scratch, y,
                                           nullptr, 0, cap);
    check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (route[i] == 1) {
            for (int j = 0; j < d; ++j) if (out[i * d + j] != 0) return 8;
        } else if (!experts[route[i]].check(out.data() + i * d, 0.0001f)) return 9;
    }

    // 3) KIND=1 low bitrate (k2=2, k2=3) and KIND=3 high bitrate (k2=12) parity against reference v8.
    constexpr int kExtraTypes[4] = {162, 163, 170, 172};   // k2 = 2, 3, 10, 12
    for (int t = 0; t < 4; ++t) {
        const int ty = kExtraTypes[t];
        const size_t bl_bytes = cpu::exl3_gateless_blob_bytes(ty, ty, d, f);
        std::vector<uint8_t> bl(bl_bytes);
        for (size_t j = 0; j < bl_bytes - cpu::exl3_gateless_vec_bytes(d, f); ++j) bl[j] = (uint8_t) rng();
        const size_t vo = bl_bytes - cpu::exl3_gateless_vec_bytes(d, f);
        for (int j = 0; j < 2 * (d + f); ++j) {
            const bool inp = j < d || (j >= d + f && j < d + 2 * f);
            float sc = std::uniform_real_distribution<float>(0.6f, 1.4f)(rng) * (inp ? 0.02f : 1.f);
            exl3_reference::put_f16(bl.data() + vo + 2 * j, rng() & 1 ? sc : -sc);
        }
        unsigned long long bptr = (unsigned long long) device(bl.size(), bl.data());
        int32_t s_arr[2] = {0, 1}, zero = 0, one = 1;
        uint32_t u_vo = (uint32_t) vo, u_do = (uint32_t) cpu::exl3_matrix_bytes(ty, d, f);
        k::Exl3RateBucket bk_one{ty, 0, 1, 0};
        std::vector<float> out_ref(d), out_dev(d);
        check(cudaMemset(y, 0, d * sizeof(float)));
        k::exl3_expert_grouped_gateless_v8(d, f, device(1, &bptr), device(2, s_arr), device(1, &one),
                                           device(1, &zero), device(1, &zero), device(1, &u_vo), device(1, &u_do),
                                           device(1, &zero), &bk_one, 1, device(1, &zero), &bk_one, 1, 1, d_x,
                                           scratch, y, nullptr, cap);
        check(cudaMemcpy(out_ref.data(), y, d * sizeof(float), cudaMemcpyDeviceToHost));

        k::Exl3GatelessDesc ed = k::exl3_gateless_desc(ty, ty, d, f);
        check(cudaMemset(y, 0, d * sizeof(float)));
        k::exl3_expert_grouped_gateless_v8_dev(d, f, device(1, &ed), device(1, &zero), device(1, &bptr),
                                               device(2, s_arr), device(1, &one), device(1, &zero), device(1, &zero),
                                               1, 1, d_x, scratch, y, nullptr, 0, cap);
        check(cudaMemcpy(out_dev.data(), y, d * sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < d; ++j) {
            if (!std::isfinite(out_dev[j]) || std::abs(out_dev[j] - out_ref[j]) > 1e-6f + 0.0001f * std::abs(out_ref[j]))
                return 10 + t;
        }
    }
    return 0;
}
