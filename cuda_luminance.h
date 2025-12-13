#pragma once

#include "NVidiaMemoryBlock.h"

#include <cuda.h>

class CUDAImageLuminance
{
public:
    CUDAImageLuminance(size_t width, size_t height);
    ~CUDAImageLuminance();

    [[nodiscard]] uint64_t total_luminance(const nvidia::NVidiaMemoryBlock& block) const;

private:
    const size_t width_;
    const size_t height_;
    CUstream stream_;
    unsigned int* d_block_sums_;
    unsigned long long* d_final_sum_;
};