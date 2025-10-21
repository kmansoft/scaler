#include "resizer_cuda.h"

#include <cuda.h>
#include <nvcuvid.h>

#include <cstdio>

#include "cuda_resizer_impl_bilinear.h"
#include "cuda_resizer_impl_bicubic.h"
#include "cuda_resizer_impl_lanczos.h"
#include "image.h"
#include "NVidiaMemoryPool.h"

namespace
{

bool g_cuda_init_done = false;
CUdevice g_cuda_device;
CUcontext g_cuda_context;

struct CodecWithName
{
    const cudaVideoCodec codec;
    const char* const name;
};

CodecWithName g_codec_list[] = {
    { cudaVideoCodec_VP8, "VP8" },
    { cudaVideoCodec_VP9, "VP9" },
    { cudaVideoCodec_H264, "H264" },
    { cudaVideoCodec_HEVC, "HEVC" },
    { cudaVideoCodec_AV1, "AV1" }
};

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

    for (const auto& codec : g_codec_list) {
        CUVIDDECODECAPS decodeCaps = {};
        decodeCaps.eCodecType = codec.codec;
        decodeCaps.eChromaFormat = cudaVideoChromaFormat_420;
        decodeCaps.nBitDepthMinus8 = 0; // 8-bit

        CUresult result = cuvidGetDecoderCaps(&decodeCaps);

        if (result == CUDA_SUCCESS && decodeCaps.bIsSupported) {
            printf("Codec supported: %4s, max_width=%d, max_height=%d, num_decoder=%d\n",
                   codec.name,
                   decodeCaps.nMaxWidth,
                   decodeCaps.nMaxHeight,
                   decodeCaps.nNumNVDECs);
        }
    }
}

void free_output_image(uint8_t* ptr)
{
    free(ptr);
}

}

ResizerCUDA::ResizerCUDA(int src_width, int src_height,
                         int dst_width, int dst_height,
                         Algo algo)
    : Resizer(src_width, src_height, dst_width, dst_height),
      src_width_(src_width), src_height_(src_height),
      dst_width_(dst_width), dst_height_(dst_height)
{
    cuda_init_once();

    pool_ = std::make_shared<nvidia::NVidiaMemoryPool>();

    const auto src_size = src_width * src_height * 3 / 2;
    const auto dst_size = dst_width * dst_height * 3 / 2;

    if (algo == Algo::kBilinear) {
        impl_ = std::make_shared<CUDAImageResizerBilinear>(pool_, src_size, dst_size);
    } else if (algo == Algo::kBicubic) {
        impl_ = std::make_shared<CUDAImageResizerBicubic>(pool_, src_size, dst_size);
    } else if (algo == Algo::kLanczos) {
        impl_ = std::make_shared<CUDAImageResizerLanczos>(pool_, src_size, dst_size);
    }
}

ResizerCUDA::~ResizerCUDA()
{
}

std::shared_ptr<Image> ResizerCUDA::resize_nv12(const std::shared_ptr<Image>& source)
{
    uint8_t* src_plane[4] = {};
    int src_offset[4] = {};
    source->get_planes(src_plane, src_offset);

    const auto dst_size = dst_width_ * dst_height_ * 3 / 2;
    const auto dst_ptr = static_cast<uint8_t*>(malloc(dst_size));

    if (!impl_->resizeNV12(src_plane[0], dst_ptr, src_width_, src_height_, dst_width_, dst_height_)) {
        printf("CUDA resizer failed\n");
        return {};
    }

    return std::make_shared<Image>(dst_width_,
                                   dst_height_,
                                   dst_ptr,
                                   free_output_image);
}