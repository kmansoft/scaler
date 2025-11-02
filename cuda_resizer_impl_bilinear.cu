#include "cuda_resizer_impl_bilinear.h"
#include "NVidiaMemoryPool.h"

#include <cstdio>
#include <cuda.h>

__global__ void resize_nv12_kernel_bilinear(
    cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
    uint8_t* dst_buffer,
    int src_width, int src_height,
    int dst_width, int dst_height,
    size_t dst_y_offset, size_t dst_uv_offset,
    float crop_offset_x, float crop_offset_y, float inv_scale)
{
    int dst_x_coord = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y_coord = blockIdx.y * blockDim.y + threadIdx.y;

    // Get destination plane pointers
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

        float wx = src_x_f - x0;
        float wy = src_y_f - y0;

        // Sample from texture (returns normalized float in [0, 1])
        float x0_pos = x0 + 0.5f;
        float y0_pos = y0 + 0.5f;
        float x1_pos = x0_pos + 1.0f;
        float y1_pos = y0_pos + 1.0f;

        // Convert to normalized texture coordinates [0, 1]
        float tex_x0 = x0_pos / (float)src_width;
        float tex_y0 = y0_pos / (float)src_height;
        float tex_x1 = x1_pos / (float)src_width;
        float tex_y1 = y1_pos / (float)src_height;

        float p00 = tex2D<float>(tex_y, tex_x0, tex_y0) * 255.0f;
        float p01 = tex2D<float>(tex_y, tex_x1, tex_y0) * 255.0f;
        float p10 = tex2D<float>(tex_y, tex_x0, tex_y1) * 255.0f;
        float p11 = tex2D<float>(tex_y, tex_x1, tex_y1) * 255.0f;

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

        float wx = src_chroma_x - x0;
        float wy = src_chroma_y - y0;

        // Sample from texture (returns float2 with U and V in [0, 1])
        float x0_pos = x0 + 0.5f;
        float y0_pos = y0 + 0.5f;
        float x1_pos = x0_pos + 1.0f;
        float y1_pos = y0_pos + 1.0f;

        // Convert to normalized texture coordinates [0, 1]
        float tex_x0 = x0_pos / (float)chroma_src_width;
        float tex_y0 = y0_pos / (float)chroma_src_height;
        float tex_x1 = x1_pos / (float)chroma_src_width;
        float tex_y1 = y1_pos / (float)chroma_src_height;

        float2 uv00 = tex2D<float2>(tex_uv, tex_x0, tex_y0);
        float2 uv01 = tex2D<float2>(tex_uv, tex_x1, tex_y0);
        float2 uv10 = tex2D<float2>(tex_uv, tex_x0, tex_y1);
        float2 uv11 = tex2D<float2>(tex_uv, tex_x1, tex_y1);

        float u_interpolated = (uv00.x * (1 - wx) * (1 - wy) +
                                uv01.x * wx * (1 - wy) +
                                uv10.x * (1 - wx) * wy +
                                uv11.x * wx * wy) * 255.0f;

        float v_interpolated = (uv00.y * (1 - wx) * (1 - wy) +
                                uv01.y * wx * (1 - wy) +
                                uv10.y * (1 - wx) * wy +
                                uv11.y * wx * wy) * 255.0f;

        // Write interleaved UV to destination
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2] = (uint8_t)(u_interpolated + 0.5f);
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2 + 1] = (uint8_t)(v_interpolated + 0.5f);
    }
}

CUDAImageResizerBilinear::CUDAImageResizerBilinear(const std::shared_ptr<nvidia::NVidiaMemoryPool>& pool,
                                                   size_t max_dst_width, size_t max_dst_height)
    : max_dst_width(max_dst_width), max_dst_height(max_dst_height)
{
    // Allocate GPU buffer
    d_dst_buffer = pool->allocateNV12(max_dst_width, max_dst_height);
    if (!d_dst_buffer) {
        printf("CUDA memory allocation failed\n");
        exit(1);
    }
}

CUDAImageResizerBilinear::~CUDAImageResizerBilinear()
{
}

bool CUDAImageResizerBilinear::resizeNV12(cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
                                          uint8_t* dst_nv12_buffer,
                                          int src_width, int src_height,
                                          int dst_width, int dst_height)
{
    // Calculate buffer sizes
    size_t dst_total_size = dst_width * dst_height * 3 / 2;

    if (dst_width > max_dst_width || dst_height > max_dst_height) {
        fprintf(stderr, "Buffer size exceeds allocated GPU memory\n");
        return false;
    }

    // Calculate plane offsets
    size_t dst_y_offset = 0;
    size_t dst_uv_offset = dst_width * dst_height;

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
        tex_y,
        tex_uv,
        d_dst_buffer.uint8_ptr(),
        src_width,
        src_height,
        dst_width,
        dst_height,
        dst_y_offset,
        dst_uv_offset,
        crop_offset_x,
        crop_offset_y,
        inv_scale
        );

    // Check for kernel launch errors
    cudaError_t cuda_result = cudaGetLastError();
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