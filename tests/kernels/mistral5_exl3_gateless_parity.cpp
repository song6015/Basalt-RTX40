#include "mistral5_exl3_fixture.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace gateless;
    std::mt19937 rng(579);
    std::vector<Expert> exps;
    std::vector<cpu::NativeFmt> fmts;
    std::vector<std::vector<float>> refs(n);
    std::vector<std::vector<float>> pool_out(n);
    std::vector<cpu::ExpertJobMulti> jobs(n);
    for (int i = 0; i < n; ++i) {
        exps.emplace_back(i, rng);
        refs[i].assign(d, 0.f);
        pool_out[i].assign(d, 0.f);
        const float* x = exps[i].x.data();
        float* y = refs[i].data();
        cpu::exl3_gateless_up_down(cpu::exl3_isa(), exps[i].u, exps[i].v, exps[i].blob.data(), &x, 1, d, f, cap, &y);
        if (!exps[i].check(y, 0.001f)) return 1;
        cpu::NativeFmt nf{};
        std::string err;
        if (!cpu::native_fmt(exps[i].u, exps[i].v, d, f, nf, err)) {
            std::fprintf(stderr, "native_fmt failed: %s\n", err.c_str());
            return 2;
        }
        cpu::native_fmt_gateless(nf, cap);
        fmts.push_back(nf);
    }
    for (int i = 0; i < n; ++i) {
        jobs[i].blob = exps[i].blob.data();
        jobs[i].fmt = &fmts[i];
        jobs[i].nt = 1;
        jobs[i].nact[0] = (const uint8_t*) exps[i].x.data();
        jobs[i].out[0] = pool_out[i].data();
    }
    cpu::ExpertPool pool(4);
    pool.start_split_multi_native(fmts[0], jobs.data(), n);
    pool.finish_split_multi_native();
    float max_diff = 0.f;
    for (int i = 0; i < n; ++i) {
        for (int r = 0; r < d; ++r) {
            const float diff = std::fabs(pool_out[i][r] - refs[i][r]);
            if (diff > max_diff) max_diff = diff;
        }
    }
    std::printf("mistral5_exl3_gateless_parity: pool_vs_ref max_diff=%.8g\n", max_diff);
    return max_diff <= 1e-6f ? 0 : 3;
}
