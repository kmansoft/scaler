#pragma once

namespace nvidia
{
class NVidiaMemoryBlock;
}

#include <cstdint>
#include <cuda.h>

struct CUDALuminanceState {
    uint32_t width = 0;
    uint32_t height = 0;

    unsigned int* d_block_sums = nullptr;
    unsigned long long* d_final_sum = nullptr;
    CUstream stream = nullptr;

    ~CUDALuminanceState();
};

bool compute_total_cuda_luminance(CUDALuminanceState& state,
                                  uint64_t& out_luminance,
                                  const uint8_t* nv12,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t pitch);
