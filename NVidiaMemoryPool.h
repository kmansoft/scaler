#pragma once

#include <cuda.h>
#include <deque>
#include <memory>
#include <mutex>

namespace nvidia
{

class NVidiaMemoryBlock;

// Manages allocations of memory blocks on the devices. When freeing, blocks are placed into a cache (up to a certain count)
// and allocations are first fulfilled from this cache.

class NVidiaMemoryPool : public std::enable_shared_from_this<NVidiaMemoryPool>
{
public:
    NVidiaMemoryPool();
    ~NVidiaMemoryPool();

    // Allocate pitched memory for NV12 format (width x height Y plane + width x height/2 UV plane)
    NVidiaMemoryBlock allocateNV12(size_t width, size_t height);
    void freeNV12(CUdeviceptr ptr, size_t size, size_t pitch, size_t width, size_t height);

private:
    void init();

    std::mutex mutex_;
    CUcontext context_;

    struct CacheItem
    {
        CUdeviceptr ptr;
        size_t size;
        size_t pitch;
        size_t width;
        size_t height;

        CacheItem(CUdeviceptr ptr, size_t size, size_t pitch, size_t width, size_t height)
            : ptr(ptr), size(size), pitch(pitch), width(width), height(height)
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