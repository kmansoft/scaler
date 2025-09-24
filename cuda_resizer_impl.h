#pragma once

#include <cuda.h>
#include <memory>

class CUDAImageResizer
{

public:
    CUDAImageResizer(size_t max_src_buffer_size, size_t max_dst_buffer_size);

    ~CUDAImageResizer();

    bool resizeYUV420(uint8_t* src_yuv_buffer, uint8_t* dst_yuv_buffer,
                      int src_width, int src_height,
                      int dst_width, int dst_height);

private:
    uint8_t* d_src_buffer;
    uint8_t* d_dst_buffer;
    size_t max_src_size;
    size_t max_dst_size;
};
