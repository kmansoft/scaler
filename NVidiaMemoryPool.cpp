#include "NVidiaMemoryPool.h"
#include "NVidiaMemoryBlock.h"

#include <cassert>
#include <cstdio>
#include <cuda_runtime_api.h>

// A pool of CUDA device-side memory blocks
//
// https://docs.nvidia.com/cuda/cuda-c-programming-guide
//

namespace
{

constexpr auto kCacheSize = 12u;

class TempContext
{
public:
    explicit TempContext(CUcontext context);
    ~TempContext();

    [[nodiscard]] explicit operator bool() const
    {
        return pushed_;
    }

private:
    bool pushed_;
};

TempContext::TempContext(CUcontext context) : pushed_(false)
{
    if (context) {
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            pushed_ = true;
        }
    }
}

TempContext::~TempContext()
{
    if (pushed_) {
        cuCtxPopCurrent(nullptr);
    }
}

}

namespace nvidia
{
NVidiaMemoryPool::NVidiaMemoryPool()
    : context_(nullptr),
      metrics_alloc_all_(0), metrics_alloc_hit_(0), metrics_free_all_(0), metrics_free_hit_(0)
{
    init();
}

NVidiaMemoryPool::~NVidiaMemoryPool()
{
    std::lock_guard lock(mutex_);

    if (context_ != nullptr) {
        std::printf("NV: memory pool dtor - %zu allocations, %zu cache hits, %zu free, %zu cache hits\n",
                    metrics_alloc_all_,
                    metrics_alloc_hit_,
                    metrics_free_all_,
                    metrics_free_hit_);

        if (!cache_.empty()) {
            TempContext temp{ context_ };
            if (!temp) {
                // WARNING
            } else {
                for (const auto& item : cache_) {
                    if (cuMemFree(item.ptr) != CUDA_SUCCESS) {
                        // WARNING
                    }
                }
            }
            cache_.clear();
        }
        if (cuCtxDestroy(context_) != CUDA_SUCCESS) {
            // WARNING
        }
        context_ = nullptr;
    }
}

NVidiaMemoryBlock NVidiaMemoryPool::allocateNV12(size_t width, size_t height)
{
    std::lock_guard lock(mutex_);

    if (context_ == nullptr || width == 0 || height == 0) {
        return {};
    }

    metrics_alloc_all_ += 1;

    const auto self = shared_from_this();

    if (!cache_.empty()) {
        // Look for cached block with sufficient dimensions
        const auto end = cache_.end();
        auto best = end;

        for (auto iter = cache_.begin(); iter != end; ++iter) {
            if (iter->width == width && iter->height == height) {
                // Exact match - return immediately
                NVidiaMemoryBlock block{ self, iter->ptr, iter->size, iter->pitch, iter->width, iter->height };
                cache_.erase(iter);
                metrics_alloc_hit_ += 1;
                return std::move(block);
            }
            if (iter->width >= width && iter->height >= height) {
                // Sufficiently large
                if (best == end || iter->size < best->size) {
                    // Use the smallest of all those that fit
                    best = iter;
                }
            }
        }

        if (best != end) {
            // Found a block we can use
            NVidiaMemoryBlock block{ self, best->ptr, best->size, best->pitch, best->width, best->height };
            cache_.erase(best);
            metrics_alloc_hit_ += 1;
            return std::move(block);
        }
    }

    // Couldn't find a usable memory block in the cache, allocate a new one with pitch
    TempContext temp(context_);
    if (!temp) {
        // ERROR
        return {};
    }

    CUdeviceptr ptr = 0;
    size_t pitch = 0;

    // For NV12: Y plane (height rows) + UV plane (height/2 rows)
    // Total height = height + height/2 = height * 3/2
    const size_t total_height = height + height / 2;

    // Allocate pitched memory: width in bytes, total_height in rows
    if (cuMemAllocPitch(&ptr, &pitch, width, total_height, 16) != CUDA_SUCCESS || ptr == 0) {
        // ERROR
        return {};
    }

    // Calculate actual allocated size
    const size_t actual_size = pitch * total_height;

    return { self, ptr, actual_size, pitch, width, height };
}

void NVidiaMemoryPool::freeNV12(CUdeviceptr ptr, size_t size, size_t pitch, size_t width, size_t height)
{
    if (ptr == 0) {
        return;
    }

    std::lock_guard lock(mutex_);

    metrics_free_all_ += 1;

    if (cache_.size() == kCacheSize) {
        // The cache is at max size, erase the oldest item
        TempContext temp{ context_ };
        if (!temp) {
            // ERROR
            return;
        }

        if (cuMemFree(cache_.back().ptr) != CUDA_SUCCESS) {
            // WARNING
        }
        cache_.pop_back();
    } else {
        metrics_free_hit_ += 1;
    }

    // Push the new entry at the front
    cache_.emplace_front(ptr, size, pitch, width, height);
}

void NVidiaMemoryPool::init()
{
    CUresult cu_res;

    CUdevice device;
    cu_res = cuDeviceGet(&device, 0);
    if (cu_res != CUDA_SUCCESS) {
        // ERROR
        return;
    }

#if CUDA_VERSION >= 13000
    cu_res = cuCtxCreate(&context_, nullptr, 0, device);
#else
    cu_res = cuCtxCreate(&context_, 0, device);
#endif
    if (cu_res != CUDA_SUCCESS) {
        // ERROR
        return;
    }
}

}