#pragma once

#include <cuda_runtime.h>

class CUDAImageResizer
{
public:
    virtual ~CUDAImageResizer() = default;

    virtual bool resizeNV12(cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
                            uint8_t* dst_nv12_buffer,
                            int src_width, int src_height,
                            int dst_width, int dst_height,
                            cudaStream_t stream) = 0;
};