#pragma once

class CUDAImageResizer
{
public:
    virtual ~CUDAImageResizer() = default;

    virtual bool resizeYUV420(uint8_t* src_yuv_buffer, uint8_t* dst_yuv_buffer,
                              int src_width, int src_height,
                              int dst_width, int dst_height) = 0;
};