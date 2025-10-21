#pragma once

class CUDAImageResizer
{
public:
    virtual ~CUDAImageResizer() = default;

    virtual bool resizeNV12(uint8_t* src_nv12_buffer, uint8_t* dst_nv12_buffer,
                            int src_width, int src_height,
                            int dst_width, int dst_height) = 0;
};