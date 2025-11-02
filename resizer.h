#pragma once

#include <cstdint>
#include <memory>

class Image;

class Resizer
{
public:
    Resizer(int src_width, int src_height,
            int dst_width, int dst_height);
    virtual ~Resizer();

    virtual std::shared_ptr<Image> resize_nv12(const std::shared_ptr<Image>& source) = 0;
};