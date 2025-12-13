#pragma once

#include "NVidiaMemoryBlock.h"
#include "cuda_resizer_impl.h"
#include "resizer.h"

#include <cuda.h>

class CUDAImageResizer;

namespace nvidia
{

class NVidiaMemoryPool;

}

// ImageCUDA

class ImageCUDA
{
public:
    ImageCUDA(nvidia::NVidiaMemoryBlock&& block);
    ~ImageCUDA();

    [[nodiscard]] const nvidia::NVidiaMemoryBlock& get_block() const;

private:
    nvidia::NVidiaMemoryBlock block_;
};

// ResizerCUDA

class ResizerCUDA final : public Resizer
{
public:
    enum class Algo {
        kBilinear,
        kBicubic,
        kLanczos
    };

    static bool is_enabled();

    ResizerCUDA(int src_width, int src_height, int dst_width, int dst_height, Algo algo);
    ~ResizerCUDA() override;

    std::shared_ptr<Image> resize_nv12(const std::shared_ptr<Image>& source) override;

private:
    const int src_width_;
    const int src_height_;
    const int dst_width_;
    const int dst_height_;

    cudaStream_t stream_;

    std::shared_ptr<nvidia::NVidiaMemoryPool> pool_;
    std::shared_ptr<CUDAImageResizer> impl_;
};