#include "NVidiaMemoryBlock.h"

#include "NVidiaMemoryPool.h"

namespace nvidia
{

NVidiaMemoryBlock::NVidiaMemoryBlock()
    : ptr_(0), size_(0), pitch_(0), width_(0), height_(0)
{

}

NVidiaMemoryBlock::NVidiaMemoryBlock(const std::shared_ptr
                                     <NVidiaMemoryPool>& pool,
                                     CUdeviceptr ptr, size_t size, size_t pitch, size_t width, size_t height)
    : pool_(pool), ptr_(ptr), size_(size), pitch_(pitch), width_(width), height_(height)
{
}

NVidiaMemoryBlock::~NVidiaMemoryBlock()
{
    if (ptr_) {
        pool_->freeNV12(ptr_, size_, pitch_, width_, height_);
    }
}

NVidiaMemoryBlock::NVidiaMemoryBlock(NVidiaMemoryBlock&& other) noexcept
    : pool_(std::move(other.pool_)), ptr_(other.ptr_), size_(other.size_),
      pitch_(other.pitch_), width_(other.width_), height_(other.height_)
{
    other.pool_.reset();
    other.ptr_ = 0;
    other.size_ = 0;
    other.pitch_ = 0;
    other.width_ = 0;
    other.height_ = 0;
}

NVidiaMemoryBlock& NVidiaMemoryBlock::operator=(NVidiaMemoryBlock&& other) noexcept
{
    if (this != &other) {
        if (ptr_) {
            pool_->freeNV12(ptr_, size_, pitch_, width_, height_);
        }

        pool_ = std::move(other.pool_);
        ptr_ = other.ptr_;
        size_ = other.size_;
        pitch_ = other.pitch_;
        width_ = other.width_;
        height_ = other.height_;

        other.pool_.reset();
        other.ptr_ = 0;
        other.size_ = 0;
        other.pitch_ = 0;
        other.width_ = 0;
        other.height_ = 0;
    }

    return *this;
}

}