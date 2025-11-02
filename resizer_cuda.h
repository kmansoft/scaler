#pragma once

#include "resizer.h"
#include "NVidiaMemoryBlock.h"
#include "cuda_resizer_impl.h"

#include <cuda.h>

class CUDAImageResizer;

namespace nvidia
{

class NVidiaMemoryPool;

}

class ResizerCUDA final : public Resizer
{
public:
    enum class Algo
    {
        kBilinear, kBicubic, kLanczos
    };

    ResizerCUDA(int src_width, int src_height,
                int dst_width, int dst_height,
                Algo algo);
    ~ResizerCUDA() override;

    std::shared_ptr<Image> resize_nv12(const std::shared_ptr<Image>& source) override;

private:
    const int src_width_;
    const int src_height_;
    const int dst_width_;
    const int dst_height_;

    nvidia::NVidiaMemoryBlock src_block_;
    cudaStream_t stream_;

    std::shared_ptr<nvidia::NVidiaMemoryPool> pool_;
    std::shared_ptr<CUDAImageResizer> impl_;
};