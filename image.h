#pragma once

#include <cstdint>
#include <functional>

class Image
{
public:
    using Deleter = std::function<void(uint8_t*)>;

    Image(int width, int height, uint8_t* ptr,
          const Deleter& deleter);
    ~Image();

    [[nodiscard]] int get_width() const
    {
        return width_;
    }

    [[nodiscard]] int get_height() const
    {
        return height_;
    }

    void get_planes(const uint8_t* plane[4], int offset[4]);

    static int image_size(int width, int height);

private:
    const int width_;
    const int height_;
    uint8_t* const ptr_;
    const Deleter deleter_;
};