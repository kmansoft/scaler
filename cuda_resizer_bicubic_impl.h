#pragma once

#include <cuda.h>
#include <memory>

#include "cuda_resizer_impl.h"

class CUDAImageResizerBicubic : public CUDAImageResizer
{

public:
    CUDAImageResizerBicubic(size_t max_src_buffer_size, size_t max_dst_buffer_size);

    ~CUDAImageResizerBicubic() override;

    bool resizeYUV420(uint8_t* src_yuv_buffer, uint8_t* dst_yuv_buffer,
                      int src_width, int src_height,
                      int dst_width, int dst_height) override;

private:
    uint8_t* d_src_buffer;
    uint8_t* d_dst_buffer;
    size_t max_src_size;
    size_t max_dst_size;
};