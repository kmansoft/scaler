#include "image.h"

#include <cstdint>

Image::Image(int width, int height, uint8_t* ptr, const Deleter& deleter)
    : width_(width)
    , height_(height)
    , ptr_(ptr)
    , deleter_(deleter)
{
}

Image::~Image()
{
    if (ptr_) {
        deleter_(ptr_);
    }
}

void Image::get_planes(uint8_t* plane[4], int offset[4])
{
    int y_size = width_ * height_;

    plane[0] = ptr_;
    plane[1] = ptr_ + y_size;
    plane[2] = nullptr;
    plane[3] = nullptr;

    offset[0] = 0;
    offset[1] = y_size;
    offset[2] = 0;
    offset[3] = 0;
}

std::shared_ptr<ImageCUDA> Image::get_image_cuda() const
{
    return image_cuda_;
}

void Image::set_image_cuda(const std::shared_ptr<ImageCUDA>& image)
{
    image_cuda_ = image;
}

int Image::image_size(int width, int height)
{
    const auto y_size = width * height;
    const auto uv_size = (width / 2) * (height / 2);

    return y_size + uv_size + uv_size;
}
