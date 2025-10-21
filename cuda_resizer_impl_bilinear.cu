#include "cuda_resizer_impl_bilinear.h"
#include "NVidiaMemoryPool.h"

#include <cstdio>
#include <cuda.h>

__global__ void resize_nv12_kernel_bilinear(
    const uint8_t* src_buffer, uint8_t* dst_buffer,
    int src_width, int src_height,
    int dst_width, int dst_height,
    size_t src_y_offset, size_t src_uv_offset,
    size_t dst_y_offset, size_t dst_uv_offset,
    float crop_offset_x, float crop_offset_y, float inv_scale)
{
    int dst_x_coord = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y_coord = blockIdx.y * blockDim.y + threadIdx.y;

    // Get plane pointers
    auto src_y = src_buffer + src_y_offset;
    auto src_uv = src_buffer + src_uv_offset;

    auto dst_y = dst_buffer + dst_y_offset;
    auto dst_uv = dst_buffer + dst_uv_offset;

    // Process Y plane (full resolution)
    if (dst_x_coord < dst_width && dst_y_coord < dst_height) {
        // Map destination coordinate to source with aspect-ratio-preserving crop
        float src_x_f = (dst_x_coord + crop_offset_x) * inv_scale;
        float src_y_f = (dst_y_coord + crop_offset_y) * inv_scale;

        // Bilinear interpolation for Y plane
        int x0 = (int)src_x_f;
        int y0 = (int)src_y_f;

        // Clamp to valid source bounds
        x0 = max(0, min(x0, src_width - 1));
        y0 = max(0, min(y0, src_height - 1));

        int x1 = min(x0 + 1, src_width - 1);
        int y1 = min(y0 + 1, src_height - 1);

        float wx = src_x_f - x0;
        float wy = src_y_f - y0;

        uint8_t p00 = src_y[y0 * src_width + x0];
        uint8_t p01 = src_y[y0 * src_width + x1];
        uint8_t p10 = src_y[y1 * src_width + x0];
        uint8_t p11 = src_y[y1 * src_width + x1];

        float interpolated = p00 * (1 - wx) * (1 - wy) +
                             p01 * wx * (1 - wy) +
                             p10 * (1 - wx) * wy +
                             p11 * wx * wy;

        dst_y[dst_y_coord * dst_width + dst_x_coord] = (uint8_t)(interpolated + 0.5f);
    }

    // Process UV plane (quarter resolution, interleaved in NV12)
    int chroma_dst_x = dst_x_coord / 2;
    int chroma_dst_y = dst_y_coord / 2;
    int chroma_dst_width = dst_width / 2;
    int chroma_dst_height = dst_height / 2;
    int chroma_src_width = src_width / 2;
    int chroma_src_height = src_height / 2;

    if (chroma_dst_x < chroma_dst_width && chroma_dst_y < chroma_dst_height) {
        // Map destination coordinate to source with aspect-ratio-preserving crop
        float src_chroma_x = (chroma_dst_x + crop_offset_x / 2.0f) * inv_scale;
        float src_chroma_y = (chroma_dst_y + crop_offset_y / 2.0f) * inv_scale;

        int x0 = (int)src_chroma_x;
        int y0 = (int)src_chroma_y;

        // Clamp to valid source bounds
        x0 = max(0, min(x0, chroma_src_width - 1));
        y0 = max(0, min(y0, chroma_src_height - 1));

        int x1 = min(x0 + 1, chroma_src_width - 1);
        int y1 = min(y0 + 1, chroma_src_height - 1);

        float wx = src_chroma_x - x0;
        float wy = src_chroma_y - y0;

        // U component interpolation (NV12: interleaved, U at even indices)
        uint8_t u00 = src_uv[y0 * src_width + x0 * 2];
        uint8_t u01 = src_uv[y0 * src_width + x1 * 2];
        uint8_t u10 = src_uv[y1 * src_width + x0 * 2];
        uint8_t u11 = src_uv[y1 * src_width + x1 * 2];

        float u_interpolated = u00 * (1 - wx) * (1 - wy) +
                               u01 * wx * (1 - wy) +
                               u10 * (1 - wx) * wy +
                               u11 * wx * wy;

        // V component interpolation (NV12: interleaved, V at odd indices)
        uint8_t v00 = src_uv[y0 * src_width + x0 * 2 + 1];
        uint8_t v01 = src_uv[y0 * src_width + x1 * 2 + 1];
        uint8_t v10 = src_uv[y1 * src_width + x0 * 2 + 1];
        uint8_t v11 = src_uv[y1 * src_width + x1 * 2 + 1];

        float v_interpolated = v00 * (1 - wx) * (1 - wy) +
                               v01 * wx * (1 - wy) +
                               v10 * (1 - wx) * wy +
                               v11 * wx * wy;

        // Write interleaved UV to destination
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2] = (uint8_t)(u_interpolated + 0.5f);
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2 + 1] = (uint8_t)(v_interpolated + 0.5f);
    }
}

CUDAImageResizerBilinear::CUDAImageResizerBilinear(const std::shared_ptr<nvidia::NVidiaMemoryPool>& pool,
                                                   size_t max_src_buffer_size, size_t max_dst_buffer_size)
{
    max_src_size = max_src_buffer_size;
    max_dst_size = max_dst_buffer_size;

    // Allocate GPU buffers
    d_src_buffer = pool->allocate(max_src_size);
    d_dst_buffer = pool->allocate(max_dst_size);

    if (!d_src_buffer || !d_dst_buffer) {
        printf("CUDA memory allocation failed\n");
        exit(1);
    }
}

CUDAImageResizerBilinear::~CUDAImageResizerBilinear()
{
}

bool CUDAImageResizerBilinear::resizeNV12(uint8_t* src_nv12_buffer, uint8_t* dst_nv12_buffer,
                                          int src_width, int src_height,
                                          int dst_width, int dst_height)
{

    // Calculate buffer sizes
    size_t src_total_size = src_width * src_height * 3 / 2; // NV12 is 1.5x Y plane
    size_t dst_total_size = dst_width * dst_height * 3 / 2;

    if (src_total_size > max_src_size || dst_total_size > max_dst_size) {
        fprintf(stderr, "Buffer size exceeds allocated GPU memory\n");
        return false;
    }

    // Calculate plane offsets
    size_t src_y_offset = 0;
    size_t src_uv_offset = src_width * src_height;

    size_t dst_y_offset = 0;
    size_t dst_uv_offset = dst_width * dst_height;

    // Copy source data to GPU
    cudaError_t cuda_result = cudaMemcpy(d_src_buffer.void_ptr(),
                                         src_nv12_buffer,
                                         src_total_size,
                                         cudaMemcpyHostToDevice);
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy to device failed: %d\n", cuda_result);
        return false;
    }

    // Calculate aspect-ratio-preserving scale and crop offsets
    float scale_x_factor = (float)dst_width / (float)src_width;
    float scale_y_factor = (float)dst_height / (float)src_height;
    float scale_factor = fmaxf(scale_x_factor, scale_y_factor); // Use larger scale to fill output

    float scaled_width = src_width * scale_factor;
    float scaled_height = src_height * scale_factor;
    float crop_offset_x = (scaled_width - dst_width) / 2.0f;
    float crop_offset_y = (scaled_height - dst_height) / 2.0f;
    float inv_scale = 1.0f / scale_factor;

    // Set up kernel launch parameters
    dim3 blockSize(16, 16);
    dim3 gridSize((dst_width + blockSize.x - 1) / blockSize.x,
                  (dst_height + blockSize.y - 1) / blockSize.y);

    // Launch resize kernel
    resize_nv12_kernel_bilinear<<<gridSize, blockSize>>>(
        d_src_buffer.uint8_ptr(),
        d_dst_buffer.uint8_ptr(),
        src_width,
        src_height,
        dst_width,
        dst_height,
        src_y_offset,
        src_uv_offset,
        dst_y_offset,
        dst_uv_offset,
        crop_offset_x,
        crop_offset_y,
        inv_scale
        );

    // Check for kernel launch errors
    cuda_result = cudaGetLastError();
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch failed: %s\n", cudaGetErrorString(cuda_result));
        return false;
    }

    // Wait for kernel to complete
    cuda_result = cudaDeviceSynchronize();
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA kernel execution failed: %d\n", cuda_result);
        return false;
    }

    // Copy result back to host
    cuda_result = cudaMemcpy(dst_nv12_buffer,
                             d_dst_buffer.void_ptr(),
                             dst_total_size,
                             cudaMemcpyDeviceToHost);
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy to host failed: %d\n", cuda_result);
        return false;
    }

    return true;
}