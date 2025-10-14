#include "NVidiaMemoryBlock.h"

#include "NVidiaMemoryPool.h"

namespace nvidia
{

NVidiaMemoryBlock::NVidiaMemoryBlock()
    : ptr_(0), size_(0)
{

}

NVidiaMemoryBlock::NVidiaMemoryBlock(const std::shared_ptr
                                     <NVidiaMemoryPool>& pool,
                                     CUdeviceptr ptr, size_t size)
    : pool_(pool), ptr_(ptr), size_(size)
{
}

NVidiaMemoryBlock::~NVidiaMemoryBlock()
{
    if (ptr_) {
        pool_->free(ptr_, size_);
    }
}

NVidiaMemoryBlock::NVidiaMemoryBlock(NVidiaMemoryBlock&& other) noexcept
    : pool_(std::move(other.pool_)), ptr_(other.ptr_), size_(other.size_)
{
    other.pool_.reset();
    other.ptr_ = 0;
    other.size_ = 0;
}

NVidiaMemoryBlock& NVidiaMemoryBlock::operator=(NVidiaMemoryBlock&& other) noexcept
{
    if (this != &other) {
        if (ptr_) {
            pool_->free(ptr_, size_);
        }

        pool_ = std::move(other.pool_);
        ptr_ = other.ptr_;
        size_ = other.size_;

        other.pool_.reset();
        other.ptr_ = 0;
        other.size_ = 0;
    }

    return *this;
}

}