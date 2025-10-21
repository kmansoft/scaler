#pragma once

#include "resizer.h"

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
    int src_width_;
    int src_height_;
    int dst_width_;
    int dst_height_;

    std::shared_ptr<nvidia::NVidiaMemoryPool> pool_;
    std::shared_ptr<CUDAImageResizer> impl_;
};