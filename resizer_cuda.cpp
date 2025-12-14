#include "resizer_cuda.h"

#include <cuda.h>
#include <nvcuvid.h>

#include <cstdio>

#include "NVidiaMemoryPool.h"
#include "cuda_resizer_impl_bicubic.h"
#include "cuda_resizer_impl_bilinear.h"
#include "cuda_resizer_impl_lanczos.h"
#include "image.h"

namespace
{

bool g_cuda_init_done = false;
CUdevice g_cuda_device;
CUcontext g_cuda_context;

struct CodecWithName {
    const cudaVideoCodec codec;
    const char* const name;
};

CodecWithName g_codec_list[] = { { cudaVideoCodec_VP8, "VP8" },
                                 { cudaVideoCodec_VP9, "VP9" },
                                 { cudaVideoCodec_H264, "H264" },
                                 { cudaVideoCodec_HEVC, "HEVC" },
                                 { cudaVideoCodec_AV1, "AV1" } };

void cuda_init_once()
{
    if (g_cuda_init_done) {
        return;
    }
    g_cuda_init_done = true;

    CUresult cu_res;

    cu_res = cuInit(0);
    if (cu_res != CUDA_SUCCESS) {
        printf("Error initializing CUDA: %d\n", cu_res);
        exit(1);
    }

    int device_count = 0;
    cu_res = cuDeviceGetCount(&device_count);
    if (cu_res != CUDA_SUCCESS) {
        printf("Error getting CUDA device count: %d\n", cu_res);
        exit(1);
    }

    if (device_count == 0) {
        printf("There are no CUDA devices\n");
        exit(1);
    }

    for (int device = 0; device < device_count; ++device) {
        char name[256];
        if (cuDeviceGetName(name, 256, device) == CUDA_SUCCESS) {
            printf("CUDA device: %s\n", name);
        }
    }

    cu_res = cuDeviceGet(&g_cuda_device, 0);
    if (cu_res != CUDA_SUCCESS) {
        printf("Error getting CUDA device: %d\n", cu_res);
        exit(1);
    }

#if CUDA_VERSION >= 13000
    cu_res = cuCtxCreate(&g_cuda_context, nullptr, 0, g_cuda_device);
#else
    cu_res = cuCtxCreate(&g_cuda_context, 0, g_cuda_device);
#endif
    if (cu_res != CUDA_SUCCESS) {
        printf("Error creating CUDA context: %d\n", cu_res);
        exit(1);
    }

    cu_res = cuCtxSetCurrent(g_cuda_context);
    if (cu_res != CUDA_SUCCESS) {
        printf("Error setting CUDA context as current: %d\n", cu_res);
        exit(1);
    }

    for (const auto& codec : g_codec_list) {
        CUVIDDECODECAPS decodeCaps = {};
        decodeCaps.eCodecType = codec.codec;
        decodeCaps.eChromaFormat = cudaVideoChromaFormat_420;
        decodeCaps.nBitDepthMinus8 = 0; // 8-bit

        cu_res = cuvidGetDecoderCaps(&decodeCaps);
        if (cu_res == CUDA_SUCCESS && decodeCaps.bIsSupported) {
            printf("Decoder supported: %4s, max_width=%d, max_height=%d, num_decoder=%d\n",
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

class TempTexture
{
public:
    TempTexture(const cudaResourceDesc* pResourceDesc, const cudaTextureDesc* pTextureDesc);
    ~TempTexture();

    cudaTextureObject_t texture;
};

TempTexture::TempTexture(const cudaResourceDesc* pResourceDesc, const cudaTextureDesc* pTextureDesc)
    : texture(0)
{
    const auto cuda_result = cudaCreateTextureObject(&texture, pResourceDesc, pTextureDesc, nullptr);
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "Failed to create Y texture object: %s\n", cudaGetErrorString(cuda_result));
        exit(1);
    }
}

TempTexture::~TempTexture()
{
    if (texture != 0) {
        cudaDestroyTextureObject(texture);
        texture = 0;
    }
}

} // namespace

// ImageCUDA

ImageCUDA::ImageCUDA(nvidia::NVidiaMemoryBlock&& block)
    : block_(std::move(block))
{
}

ImageCUDA::~ImageCUDA() = default;

const nvidia::NVidiaMemoryBlock& ImageCUDA::get_block() const
{
    return block_;
}

// ResizerCUDA

bool ResizerCUDA::is_enabled()
{
    return g_cuda_context != nullptr;
}

ResizerCUDA::ResizerCUDA(int src_width, int src_height, int dst_width, int dst_height, Algo algo)
    : Resizer(src_width, src_height, dst_width, dst_height)
    , src_width_(src_width)
    , src_height_(src_height)
    , dst_width_(dst_width)
    , dst_height_(dst_height)
    , stream_(nullptr)
{
    cuda_init_once();

    // Create a stream
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        printf("Error creating CUDA stream\n");
        exit(1);
    }

    pool_ = std::make_shared<nvidia::NVidiaMemoryPool>();

    if (algo == Algo::kBilinear) {
        impl_ = std::make_shared<CUDAImageResizerBilinear>(pool_, dst_width, dst_height);
    } else if (algo == Algo::kBicubic) {
        impl_ = std::make_shared<CUDAImageResizerBicubic>(pool_, dst_width, dst_height);
    } else if (algo == Algo::kLanczos) {
        impl_ = std::make_shared<CUDAImageResizerLanczos>(pool_, dst_width, dst_height);
    }
}

ResizerCUDA::~ResizerCUDA()
{
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

std::shared_ptr<Image> ResizerCUDA::resize_nv12(const std::shared_ptr<Image>& source)
{
    // Ensure we're using the global context for all CUDA operations

    if (cuCtxSetCurrent(g_cuda_context) != CUDA_SUCCESS) {
        printf("Error setting CUDA context\n");
        return {};
    }

    // Ensure we have the image in device memory
    cudaError_t cuda_result;

    auto image_cuda = source->get_image_cuda();
    if (!image_cuda) {
        uint8_t* src_plane[4] = {};
        int src_offset[4] = {};
        source->get_planes(src_plane, src_offset);

        auto block = pool_->allocateNV12(src_width_, src_height_);

        size_t src_total_height = src_height_ + src_height_ / 2;
        cuda_result = cudaMemcpy2DAsync(block.uint8_ptr(),
                                        block.pitch(),
                                        src_plane[0],
                                        src_width_,
                                        src_width_,
                                        src_total_height,
                                        cudaMemcpyHostToDevice,
                                        stream_);

        if (cuda_result != cudaSuccess) {
            printf("Error copying source image to NV memory\n");
            exit(1);
        }

        cuda_result = cudaStreamSynchronize(stream_);
        if (cuda_result != cudaSuccess) {
            printf("Error synchronizing the source stream\n");
            exit(1);
        }

        image_cuda = std::make_shared<ImageCUDA>(std::move(block));
        source->set_image_cuda(image_cuda);
    }

    // Image block

    const auto& image_block = image_cuda->get_block();

    // Create a temporary texture for the Y plane
    cudaResourceDesc res_desc_y = {};
    res_desc_y.resType = cudaResourceTypePitch2D;
    res_desc_y.res.pitch2D.devPtr = image_block.uint8_ptr() + 0;
    res_desc_y.res.pitch2D.desc = cudaCreateChannelDesc<uint8_t>();
    res_desc_y.res.pitch2D.width = src_width_;
    res_desc_y.res.pitch2D.height = src_height_;
    res_desc_y.res.pitch2D.pitchInBytes = image_block.pitch();

    cudaTextureDesc tex_desc_y = {};
    tex_desc_y.addressMode[0] = cudaAddressModeClamp;
    tex_desc_y.addressMode[1] = cudaAddressModeClamp;
    tex_desc_y.filterMode = cudaFilterModePoint;
    tex_desc_y.readMode = cudaReadModeNormalizedFloat;
    tex_desc_y.normalizedCoords = 1;

    TempTexture texture_y(&res_desc_y, &tex_desc_y);

    // Create a temporary texture for the UV plane (2 channels)
    int chroma_offset = image_block.pitch() * src_height_;
    int chroma_src_width = src_width_ / 2;
    int chroma_src_height = src_height_ / 2;

    cudaResourceDesc res_desc_uv = {};
    res_desc_uv.resType = cudaResourceTypePitch2D;
    res_desc_uv.res.pitch2D.devPtr = image_block.uint8_ptr() + chroma_offset;
    res_desc_uv.res.pitch2D.desc = cudaCreateChannelDesc<uchar2>();
    res_desc_uv.res.pitch2D.width = chroma_src_width;
    res_desc_uv.res.pitch2D.height = chroma_src_height;
    res_desc_uv.res.pitch2D.pitchInBytes = image_block.pitch();

    cudaTextureDesc tex_desc_uv = {};
    tex_desc_uv.addressMode[0] = cudaAddressModeClamp;
    tex_desc_uv.addressMode[1] = cudaAddressModeClamp;
    tex_desc_uv.filterMode = cudaFilterModePoint;
    tex_desc_uv.readMode = cudaReadModeNormalizedFloat;
    tex_desc_uv.normalizedCoords = 1;

    TempTexture texture_uv(&res_desc_uv, &tex_desc_uv);

    // Call the resize kernel
    const auto dst_size = dst_width_ * dst_height_ * 3 / 2;
    const auto dst_ptr = static_cast<uint8_t*>(malloc(dst_size));

    if (!impl_->resizeNV12(texture_y.texture,
                           texture_uv.texture,
                           dst_ptr,
                           src_width_,
                           src_height_,
                           dst_width_,
                           dst_height_,
                           stream_)) {
        printf("CUDA resizer failed\n");
        return {};
    }

    return std::make_shared<Image>(dst_width_, dst_height_, dst_ptr, free_output_image);
}