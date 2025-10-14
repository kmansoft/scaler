#pragma once

#include <cuda.h>
#include <deque>
#include <memory>
#include <mutex>

namespace nvidia
{

class NVidiaMemoryBlock;

class NVidiaMemoryPool : public std::enable_shared_from_this<NVidiaMemoryPool>
{
public:
    NVidiaMemoryPool();
    ~NVidiaMemoryPool();

    NVidiaMemoryBlock allocate(size_t size);
    void free(CUdeviceptr ptr, size_t size);

private:
    void init();

    std::mutex mutex_;
    CUcontext context_;

    struct CacheItem
    {
        CUdeviceptr ptr;
        size_t size;

        CacheItem(CUdeviceptr ptr, size_t size) : ptr(ptr), size(size)
        {
        }
    };

    std::deque<CacheItem> cache_;

    size_t metrics_alloc_all_;
    size_t metrics_alloc_hit_;
    size_t metrics_free_all_;
    size_t metrics_free_hit_;
};

}