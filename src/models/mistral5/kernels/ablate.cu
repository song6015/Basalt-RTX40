#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxRank = 4;

__global__ void ablate_kernel(float* __restrict__ y, int width, const float* __restrict__ basis,
                              const float* __restrict__ strengths, int rank, const int32_t* __restrict__ enabled) {
    if (*enabled == 0) return;
    const int row = blockIdx.x;
    float dots[kMaxRank] = {0.f, 0.f, 0.f, 0.f};
    float* const out = y + static_cast<size_t>(row) * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
#pragma unroll
        for (int k = 0; k < kMaxRank; ++k)
            if (k < rank) dots[k] = fmaf(out[i], basis[static_cast<size_t>(k) * width + i], dots[k]);
    }
    __shared__ float partial[kMaxRank][kThreads / 32];
#pragma unroll
    for (int k = 0; k < kMaxRank; ++k) {
        if (k >= rank) break;
        float d = dots[k];
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) d += __shfl_down_sync(0xffffffffu, d, offset);
        if ((threadIdx.x & 31) == 0) partial[k][threadIdx.x >> 5] = d;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int k = 0; k < kMaxRank; ++k) {
            if (k >= rank) break;
            float d = threadIdx.x < kThreads / 32 ? partial[k][threadIdx.x] : 0.f;
#pragma unroll
            for (int offset = 16; offset; offset >>= 1) d += __shfl_down_sync(0xffffffffu, d, offset);
            if (threadIdx.x == 0) partial[k][0] = d * strengths[k];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float correction = 0.f;
#pragma unroll
        for (int k = 0; k < kMaxRank; ++k)
            if (k < rank) correction = fmaf(partial[k][0], basis[static_cast<size_t>(k) * width + i], correction);
        out[i] -= correction;
    }
}

}  // namespace

void ablate_apply(float* y, int rows, int width, const float* basis, const float* strengths, int rank,
                  const int32_t* enabled, void* stream) {
    if (rows < 1 || width < 1 || rank < 1 || rank > kMaxRank) return;
    if (!y || !basis || !strengths || !enabled) throw std::invalid_argument("ablate_apply: null device pointer");
    ablate_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(y, width, basis, strengths, rank, enabled);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("ablate_apply: launch failed");
}

}  // namespace basalt::models::mistral5
