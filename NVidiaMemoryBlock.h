#pragma once

#include <cuda.h>
#include <memory>

namespace nvidia
{

class NVidiaMemoryPool;

// Represents a memory block allocated on the NVIDIA device. Move-only semantics.

class NVidiaMemoryBlock
{
public:
    NVidiaMemoryBlock();
    NVidiaMemoryBlock(const std::shared_ptr
                      <NVidiaMemoryPool>& pool,
                      CUdeviceptr ptr, size_t size, size_t pitch, size_t width, size_t height);

    ~NVidiaMemoryBlock();

    NVidiaMemoryBlock(const NVidiaMemoryBlock& other) = delete;
    NVidiaMemoryBlock& operator=(const NVidiaMemoryBlock& other) = delete;

    NVidiaMemoryBlock(NVidiaMemoryBlock&& other) noexcept;
    NVidiaMemoryBlock& operator=(NVidiaMemoryBlock&& other) noexcept;

    [[nodiscard]] explicit operator bool() const
    {
        return ptr_ != 0;
    }

    [[nodiscard]] CUdeviceptr device_ptr() const
    {
        return ptr_;
    }

    [[nodiscard]] void* void_ptr() const
    {
        return reinterpret_cast<void*>(ptr_);
    }

    [[nodiscard]] uint8_t* uint8_ptr() const
    {
        return reinterpret_cast<uint8_t*>(ptr_);
    }

    [[nodiscard]] size_t pitch() const
    {
        return pitch_;
    }

    [[nodiscard]] size_t width() const
    {
        return width_;
    }

    [[nodiscard]] size_t height() const
    {
        return height_;
    }

    // For NV12 format: Y plane starts at offset 0
    [[nodiscard]] size_t y_plane_offset() const
    {
        return 0;
    }

    // For NV12 format: UV plane starts after Y plane (pitch * height)
    [[nodiscard]] size_t uv_plane_offset() const
    {
        return pitch_ * height_;
    }

    [[nodiscard]] size_t size() const
    {
        return size_;
    }

private:
    std::shared_ptr<NVidiaMemoryPool> pool_;
    CUdeviceptr ptr_;
    size_t size_;
    size_t pitch_;  // Row stride in bytes (0 for non-pitched allocations)
    size_t width_;  // Width in pixels (0 for non-pitched allocations)
    size_t height_; // Height in pixels (0 for non-pitched allocations)
};

}