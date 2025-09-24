#include "image.h"

#include <cstdint>

Image::Image(int width, int height, uint8_t* ptr,
             const Deleter& deleter)
    : width_(width), height_(height), ptr_(ptr), deleter_(deleter)
{
}

Image::~Image()
{
    if (ptr_) {
        deleter_(ptr_);
    }
}

void Image::get_planes(const uint8_t* plane[4], int offset[4])
{
    int y_size = width_ * height_;
    int uv_size = (width_ / 2) * (height_ / 2);

    plane[0] = ptr_;
    plane[1] = ptr_ + y_size;
    plane[2] = ptr_ + y_size + uv_size;
    plane[3] = nullptr;

    offset[0] = 0;
    offset[1] = y_size;
    offset[2] = y_size + uv_size;
    offset[3] = 0;
}

int Image::image_size(int width, int height)
{
    const auto y_size = width * height;
    const auto uv_size = (width / 2) * (height / 2);

    return y_size + uv_size + uv_size;
}

