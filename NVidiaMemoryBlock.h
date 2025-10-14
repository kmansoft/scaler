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
                      CUdeviceptr ptr, size_t size);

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

private:
    std::shared_ptr<NVidiaMemoryPool> pool_;
    CUdeviceptr ptr_;
    size_t size_;
};

}