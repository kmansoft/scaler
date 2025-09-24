#include "resizer_cuda.h"

#include <cuda.h>
#include <cstdio>
#include "cuda_resizer_impl.h"
#include "image.h"

namespace
{

bool g_cuda_init_done = false;
CUdevice g_cuda_device;
CUcontext g_cuda_context;

void cuda_init_once()
{
    if (!g_cuda_init_done) {
        g_cuda_init_done = true;
        cuInit(0);
    }

    int device_count = 0;
    if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0) {
        printf("Error initializing CUDA\n");
        exit(1);
    }

    for (int device = 0; device < device_count; ++device) {
        char name[256];
        if (cuDeviceGetName(name, 256, device) == CUDA_SUCCESS) {
            printf("CUDA device: %s\n", name);
        }
    }

    if (cuDeviceGet(&g_cuda_device, 0) != CUDA_SUCCESS) {
        printf("Error getting CUDA device\n");
        exit(1);
    }

    if (cuCtxCreate_v2(&g_cuda_context, 0, g_cuda_device) != CUDA_SUCCESS) {
        printf("Error getting CUDA context\n");
        exit(1);
    }

    if (cuCtxSetCurrent(g_cuda_context) != CUDA_SUCCESS) {
        printf("Error setting CUDA context\n");
        exit(1);
    }
}

void free_output_image(uint8_t* ptr)
{
    free(ptr);
}

}

ResizerCUDA::ResizerCUDA(int src_width, int src_height,
                         int dst_width, int dst_height)
    : Resizer(src_width, src_height, dst_width, dst_height),
      src_width_(src_width), src_height_(src_height),
      dst_width_(dst_width), dst_height_(dst_height)
{
    cuda_init_once();

    const auto src_size = src_width * src_height * 3 / 2;
    const auto dst_size = dst_width * dst_height * 3 / 2;

    impl_ = std::make_shared<CUDAImageResizer>(src_size, dst_size);
}

ResizerCUDA::~ResizerCUDA()
{
}

std::shared_ptr<Image> ResizerCUDA::resize_yv12(const std::shared_ptr<Image>& source)
{
    uint8_t* src_plane[4] = {};
    int src_offset[4] = {};
    source->get_planes(src_plane, src_offset);

    const auto dst_size = dst_width_ * dst_height_ * 3 / 2;
    const auto dst_ptr = static_cast<uint8_t*>(malloc(dst_size));

    if (!impl_->resizeYUV420(src_plane[0], dst_ptr, src_width_, src_height_, dst_width_, dst_height_)) {
        printf("CUDA resizer failed\n");
        return {};
    }

    return std::make_shared<Image>(dst_width_,
                                   dst_height_,
                                   dst_ptr,
                                   free_output_image);
}