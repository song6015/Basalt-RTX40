#include "basalt/models/mistral5/kernels.hpp"
#include "../../src/models/mistral5/kernels/kernel_test.hpp"

using namespace basalt::models::mistral5;
using namespace basalt::models::mistral5::kernel_test;

int main() {
    constexpr int width = 3072;
    std::mt19937 rng(580);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    auto check = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); };
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU %s\n", prop.name);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto* enabled = zeros<int32_t>(1);
    double worst = 0, relative = 0;
    for (int rank = 1; rank <= 4; ++rank) {
        std::vector<float> basis(rank * width), strengths{1.15f, -0.75f, 0.9f, -1.2f};
        for (int k = 0; k < rank; ++k)
            for (int i = 0; i < width; ++i)
                basis[k * width + i] = (((i & k) == 1 || (i & k) == 2) ? -1.f : 1.f) / std::sqrt(float(width));
        auto *db = dev(basis), *ds = dev(strengths);
        for (int rows : {1, 7, 129}) {
            std::vector<float> a(rows * width), b(rows * width);
            for (float& x : a) x = d(rng);
            for (float& x : b) x = d(rng);
            auto *u = dev(a), *v = dev(b);
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            ablate_apply(u, rows, width, db, ds, rank, enabled, stream);
            ablate_apply(v, rows, width, db, ds, rank, enabled, stream);
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));
            for (int32_t on : {0, 1}) {
                check(cudaMemcpyAsync(enabled, &on, sizeof(on), cudaMemcpyHostToDevice, stream));
                check(cudaGraphLaunch(exec, stream));
                check(cudaStreamSynchronize(stream));
                const auto x = host(u, a.size()), y = host(v, b.size());
                if (!on) {
                    if (x != a || y != b) return 1;
                    continue;
                }
                check(cudaMemcpyAsync(u, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                ablate_apply(u, rows, width, db, ds, rank, enabled, stream);
                check(cudaStreamSynchronize(stream));
                if (host(u, a.size()) != x) return 1;
                for (int row = 0; row < rows; ++row) {
                    const int start = row * width;
                    double single[4]{}, dual[4]{};
                    for (int k = 0; k < rank; ++k)
                        for (int i = 0; i < width; ++i) {
                            const double w = basis[k * width + i];
                            single[k] += w * a[start + i];
                            dual[k] += w * (double(a[start + i]) + b[start + i]);
                        }
                    for (int i = 0; i < width; ++i) {
                        const int j = start + i;
                        double ref = a[j], sum = ref + b[j];
                        for (int k = 0; k < rank; ++k) {
                            const double w = double(strengths[k]) * basis[k * width + i];
                            ref -= w * single[k];
                            sum -= w * dual[k];
                        }
                        if (!std::isfinite(x[j]) || !std::isfinite(y[j])) return 1;
                        worst = std::max({worst, std::abs(x[j] - ref), std::abs((x[j] + y[j]) - sum)});
                        relative = std::max({relative, std::abs(x[j] - ref) / (std::abs(ref) + 1e-6),
                                             std::abs((x[j] + y[j]) - sum) / (std::abs(sum) + 1e-6)});
                    }
                }
            }
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
            cudaFree(u);
            cudaFree(v);
        }
        cudaFree(db);
        cudaFree(ds);
    }
    cudaFree(enabled);
    check(cudaStreamDestroy(stream));
    std::printf("rank 1..4, rows 1/7/129, graph off/on, single and dual max_abs %.9g max_rel_floor_1e-6 %.9g\n", worst, relative);
    return worst < 1e-5 ? 0 : 1;
}
