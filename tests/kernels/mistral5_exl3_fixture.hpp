#pragma once
#include "exl3_reference.hpp"

#include <algorithm>
#include <cstdio>

namespace gateless {
namespace cpu = basalt::kernels::cpu;
constexpr int d = 768, f = 2048, n = 5;
constexpr float cap = 1.25f;

struct Expert {
    int u, v;
    uint32_t down, vec;
    std::vector<uint8_t> blob;
    std::vector<float> x, ref;

    Expert(int i, std::mt19937& rng) : u(164 + i), v(164 + (i + 2) % n),
        down((uint32_t) cpu::exl3_matrix_bytes(u, d, f)), vec(down + (uint32_t) cpu::exl3_matrix_bytes(v, f, d)),
        blob(cpu::exl3_gateless_blob_bytes(u, v, d, f)), x(d), ref(d) {
        for (size_t j = 0; j < vec; ++j) blob[j] = (uint8_t) rng();
        for (int j = 0; j < 2 * (d + f); ++j) {
            const bool input = j < d || (j >= d + f && j < d + 2 * f);
            float scale = std::uniform_real_distribution<float>(0.6f, 1.4f)(rng) * (input ? 0.02f : 1.f);
            exl3_reference::put_f16(blob.data() + vec + 2 * j, rng() & 1 ? scale : -scale);
        }
        for (float& value : x) value = std::uniform_real_distribution<float>(-1, 1)(rng);
        std::vector<double> a(x.begin(), x.end()), b(f);
        apply(false, a.data(), b.data());
        for (double& value : b) {
            const double y = cap * std::tanh(value / cap);
            value = y > 0 ? y * y : 0;
        }
        apply(true, b.data(), a.data());
        std::copy(a.begin(), a.end(), ref.begin());
    }

    void apply(bool second, const double* input, double* output) const {
        const int in = second ? f : d, out = second ? d : f;
        const auto* suh = blob.data() + vec + (second ? 2 * (d + f) : 0);
        std::vector<float> inner(d * f);
        cpu::exl3_dequant_inner(second ? v : u, blob.data() + (second ? down : 0), in, out, inner.data());
        exl3_reference::matrix_d(inner, suh, suh + 2 * in, in, out, input, output);
    }

    bool check(const float* got, float tolerance) const {
        float err = 0, peak = 0;
        for (int j = 0; j < d; ++j) {
            if (!std::isfinite(got[j]) || !std::isfinite(ref[j])) return false;
            err = std::max(err, std::abs(got[j] - ref[j]));
            peak = std::max(peak, std::abs(ref[j]));
        }
        std::printf("%d/%d max abs %.7g relative to peak %.7g\n", u, v, err, err / peak);
        return peak > 0 && err < tolerance * peak;
    }
};
}  // namespace gateless
