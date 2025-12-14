#include <turbojpeg.h>
#include <cstdio>

#include "jpeg_util.h"

#include <memory>

extern "C" {

#include "libswscale/swscale.h"

}

bool readJPEGToNV12(const char* filename, uint8_t** nv12_buffer,
                    uint32_t* width, uint32_t* height,
                    size_t* y_offset, size_t* uv_offset)
{

    // Initialize TurboJPEG decompressor
    tjhandle tj_decompress = tjInitDecompress();
    if (!tj_decompress) {
        fprintf(stderr, "Failed to initialize TurboJPEG decompressor\n");
        return false;
    }

    // Read JPEG file into memory
    FILE* file = fopen(filename, "rb");
    if (!file) {
        fprintf(stderr, "Cannot open file: %s\n", filename);
        tjDestroy(tj_decompress);
        return false;
    }

    // Get file size
    fseek(file, 0, SEEK_END);
    long jpeg_size = ftell(file);
    fseek(file, 0, SEEK_SET);

    // Allocate buffer for JPEG data
    const auto jpeg_buf = std::make_unique<uint8_t[]>(jpeg_size);
    if (!jpeg_buf.get()) {
        fprintf(stderr, "Memory allocation failed\n");
        fclose(file);
        tjDestroy(tj_decompress);
        return false;
    }

    // Read JPEG data
    fread(jpeg_buf.get(), 1, jpeg_size, file);
    fclose(file);

    // Get image header information
    int width_jpeg, height_jpeg;
    int subsamp, colorspace;
    if (tjDecompressHeader3(tj_decompress,
                            jpeg_buf.get(),
                            jpeg_size,
                            &width_jpeg,
                            &height_jpeg,
                            &subsamp,
                            &colorspace) != 0) {
        fprintf(stderr, "Failed to read JPEG header: %s\n", tjGetErrorStr());
        tjDestroy(tj_decompress);
        return false;
    }

    printf("Image: %dx%d, subsampling: %d, colorspace: %d\n",
           width_jpeg,
           height_jpeg,
           subsamp,
           colorspace);

    // Calculate buffer size needed for YUV420 data
    unsigned long yuv_buf_size = tjBufSizeYUV2(width_jpeg, 1, height_jpeg, subsamp);
    const auto yuv_buffer = std::make_unique<uint8_t[]>(yuv_buf_size);
    if (!yuv_buffer.get()) {
        fprintf(stderr, "YUV buffer allocation failed\n");
        tjDestroy(tj_decompress);
        return false;
    }

    // Decompress JPEG to YUV420 format
    if (tjDecompressToYUV2(tj_decompress,
                           jpeg_buf.get(),
                           jpeg_size,
                           yuv_buffer.get(),
                           width_jpeg,
                           1,
                           height_jpeg,
                           TJFLAG_ACCURATEDCT) != 0) {
        fprintf(stderr, "JPEG decompression failed: %s\n", tjGetErrorStr());
        tjDestroy(tj_decompress);
        return false;
    }

    // Calculate plane offsets in the continuous buffer
    size_t nv12_y_size = width_jpeg * height_jpeg;
    size_t nv12_uv_size = 2 * (width_jpeg / 2) * (height_jpeg / 2);

    *nv12_buffer = static_cast<uint8_t*>(malloc(nv12_y_size + nv12_uv_size));
    *y_offset = 0;
    *uv_offset = nv12_y_size;

    // Convert from YUV12 to NV12
    const auto sws_context = sws_getContext(width_jpeg,
                                            height_jpeg,
                                            AV_PIX_FMT_YUV420P,
                                            width_jpeg,
                                            height_jpeg,
                                            AV_PIX_FMT_NV12,
                                            SWS_BILINEAR,
                                            nullptr,
                                            nullptr,
                                            nullptr
        );

    const uint8_t* const src_planes[] = {
        yuv_buffer.get(),
        yuv_buffer.get() + width_jpeg * height_jpeg,
        yuv_buffer.get() + width_jpeg * height_jpeg + (width_jpeg / 2) * (height_jpeg / 2),
    };
    const int src_strides[]{
        width_jpeg,
        width_jpeg / 2,
        width_jpeg / 2
    };
    uint8_t* const dst_planes[] = {
        *nv12_buffer,
        *nv12_buffer + nv12_y_size,
    };
    const int dst_strides[] = {
        width_jpeg,
        width_jpeg,
    };

    const auto converted_height = sws_scale(sws_context,
                                            src_planes,
                                            src_strides,
                                            0,
                                            height_jpeg,
                                            dst_planes,
                                            dst_strides);
    (void)converted_height;

    printf("NV12 buffer created: %lu bytes\n", yuv_buf_size);
    printf("Y  plane: offset %zu, size %zu\n", *y_offset, nv12_y_size);
    printf("UV plane: offset %zu, size %zu\n", *uv_offset, nv12_uv_size);

    // Set return values
    *width = width_jpeg;
    *height = height_jpeg;

    // Cleanup
    tjDestroy(tj_decompress);
    sws_freeContext(sws_context);

    return true;
}

bool encodeNV12ToJPEG(const uint8_t* nv12_buffer, int width, int height,
                      size_t y_offset, size_t uv_offset,
                      const char* output_file, int quality)
{
    tjhandle tj_compress = tjInitCompress();
    if (!tj_compress)
        return false;

    // Allocate a buffer for YUV12 data
    int yuv_y_size = width * height;
    int yuv_u_size = (width / 2) * (height / 2);
    int yuv_v_size = yuv_u_size;

    const auto yuv_buffer = std::make_unique<uint8_t[]>(yuv_y_size + yuv_u_size + yuv_v_size);

    // Convert from NV12 to YUV12
    const auto sws_context = sws_getContext(width,
                                            height,
                                            AV_PIX_FMT_NV12,
                                            width,
                                            height,
                                            AV_PIX_FMT_YUV420P,
                                            SWS_BILINEAR,
                                            nullptr,
                                            nullptr,
                                            nullptr
        );

    const uint8_t* const src_planes[] = {
        nv12_buffer + y_offset,
        nv12_buffer + uv_offset,
    };
    const int src_strides[]{
        width,
        width,
    };
    uint8_t* dst_planes[] = {
        yuv_buffer.get(),
        yuv_buffer.get() + yuv_y_size,
        yuv_buffer.get() + yuv_y_size + yuv_u_size
    };
    const int dst_strides[] = {
        width,
        width / 2,
        width / 2,
    };

    const auto converted_height = sws_scale(sws_context,
                                            src_planes,
                                            src_strides,
                                            0,
                                            height,
                                            dst_planes,
                                            dst_strides);
    (void)converted_height;

    sws_freeContext(sws_context);

    const unsigned char* jpeg_planes[] = {
        yuv_buffer.get(),
        yuv_buffer.get() + yuv_y_size,
        yuv_buffer.get() + yuv_y_size + yuv_u_size
    };

    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;

    // Encode from YUV planes directly
    int result = tjCompressFromYUVPlanes(tj_compress,
                                         jpeg_planes,
                                         width,
                                         dst_strides,
                                         height,
                                         TJSAMP_420,
                                         &jpeg_buf,
                                         &jpeg_size,
                                         quality,
                                         0);

    if (result == 0) {
        // Write to file
        FILE* file = fopen(output_file, "wb");
        if (file) {
            fwrite(jpeg_buf, 1, jpeg_size, file);
            fclose(file);
        }
    }

    tjFree(jpeg_buf);
    tjDestroy(tj_compress);

    return result == 0;
}

void free_image_memory(uint8_t* ptr)
{
    std::free(ptr);
}