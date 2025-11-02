#pragma once

#include <memory>
#include <cuda_runtime.h>

#include "cuda_resizer_impl.h"
#include "NVidiaMemoryBlock.h"

class CUDAImageResizerBilinear : public CUDAImageResizer
{

public:
    CUDAImageResizerBilinear(
        const std::shared_ptr<nvidia::NVidiaMemoryPool>& pool,
        size_t max_dst_width, size_t max_dst_height);

    ~CUDAImageResizerBilinear() override;

    bool resizeNV12(cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
                    uint8_t* dst_nv12_buffer,
                    int src_width, int src_height,
                    int dst_width, int dst_height,
                    cudaStream_t stream) override;

private:
    nvidia::NVidiaMemoryBlock d_dst_buffer;
    size_t max_dst_width;
    size_t max_dst_height;
};