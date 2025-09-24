#include <turbojpeg.h>
#include <cstdio>

#include "jpeg_util.h"

bool readJPEGToYUV420(const char* filename, uint8_t** yuv_buffer,
                      int* width, int* height,
                      size_t* y_offset, size_t* u_offset, size_t* v_offset) {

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
    const auto jpeg_buf = (unsigned char*)malloc(jpeg_size);
    if (!jpeg_buf) {
        fprintf(stderr, "Memory allocation failed\n");
        fclose(file);
        tjDestroy(tj_decompress);
        return false;
    }

    // Read JPEG data
    fread(jpeg_buf, 1, jpeg_size, file);
    fclose(file);

    // Get image header information
    int subsamp, colorspace;
    if (tjDecompressHeader3(tj_decompress, jpeg_buf, jpeg_size,
                           width, height, &subsamp, &colorspace) != 0) {
        fprintf(stderr, "Failed to read JPEG header: %s\n", tjGetErrorStr());
        free(jpeg_buf);
        tjDestroy(tj_decompress);
        return false;
    }

    printf("Image: %dx%d, subsampling: %d, colorspace: %d\n",
           *width, *height, subsamp, colorspace);

    // Calculate buffer size needed for YUV420 data
    unsigned long yuv_buf_size = tjBufSizeYUV2(*width, 1, *height, subsamp);
    *yuv_buffer = (uint8_t*)malloc(yuv_buf_size);
    if (!*yuv_buffer) {
        fprintf(stderr, "YUV buffer allocation failed\n");
        free(jpeg_buf);
        tjDestroy(tj_decompress);
        return false;
    }

    // Decompress JPEG to YUV420 format
    if (tjDecompressToYUV2(tj_decompress, jpeg_buf, jpeg_size, *yuv_buffer,
                          *width, 1, *height, TJFLAG_ACCURATEDCT) != 0) {
        fprintf(stderr, "JPEG decompression failed: %s\n", tjGetErrorStr());
        free(jpeg_buf);
        free(*yuv_buffer);
        tjDestroy(tj_decompress);
        return false;
    }

    // Calculate plane offsets in the continuous buffer
    int y_size = *width * *height;
    int uv_size = (*width / 2) * (*height / 2);

    *y_offset = 0;
    *u_offset = y_size;
    *v_offset = y_size + uv_size;

    printf("YUV420 buffer created: %lu bytes\n", yuv_buf_size);
    printf("Y plane: offset %zu, size %d\n", *y_offset, y_size);
    printf("U plane: offset %zu, size %d\n", *u_offset, uv_size);
    printf("V plane: offset %zu, size %d\n", *v_offset, uv_size);

    // Cleanup
    free(jpeg_buf);
    tjDestroy(tj_decompress);

    return true;
}

bool encodeYUVToJPEG(const uint8_t* yuv_buffer, int width, int height,
                     size_t y_offset, size_t u_offset, size_t v_offset,
                     const char* output_file, int quality) {

    tjhandle tj_compress = tjInitCompress();
    if (!tj_compress) return false;

    // Set up plane pointers
    const unsigned char* planes[3] = {
        yuv_buffer + y_offset,  // Y plane
        yuv_buffer + u_offset,  // U plane
        yuv_buffer + v_offset   // V plane
    };

    // Set up strides
    int strides[3] = {
        width,          // Y stride
        width / 2,      // U stride
        width / 2       // V stride
    };

    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;

    // Encode from YUV planes directly
    int result = tjCompressFromYUVPlanes(tj_compress, planes, width, strides, height,
                                        TJSAMP_420, &jpeg_buf, &jpeg_size,
                                        quality, 0);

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

void free_jpeg_memory(uint8_t* ptr)
{
    tjFree(ptr);
}
