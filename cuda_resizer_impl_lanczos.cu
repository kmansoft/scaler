#include "cuda_resizer_impl_lanczos.h"
#include "NVidiaMemoryPool.h"

#include <cstdio>
#include <cuda.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

__device__ float sinc(float x)
{
    if (fabsf(x) < 1e-5f) {
        return 1.0f;
    }
    float pi_x = M_PI * x;
    return sinf(pi_x) / pi_x;
}

__device__ float lanczos_weight(float x, int a = 3)
{
    x = fabsf(x);
    if (x < a) {
        return sinc(x) * sinc(x / a);
    }
    return 0.0f;
}

__global__ void resize_nv12_kernel_lanczos(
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

    const int a = 3; // Lanczos-3

    // Process Y plane (full resolution)
    if (dst_x_coord < dst_width && dst_y_coord < dst_height) {
        // Map destination coordinate to source with aspect-ratio-preserving crop
        float src_x_f = (dst_x_coord + crop_offset_x) * inv_scale;
        float src_y_f = (dst_y_coord + crop_offset_y) * inv_scale;

        // Lanczos interpolation for Y plane
        int x_base = (int)floorf(src_x_f) - (a - 1);
        int y_base = (int)floorf(src_y_f) - (a - 1);

        float dx = src_x_f - floorf(src_x_f);
        float dy = src_y_f - floorf(src_y_f);

        float sum = 0.0f;
        for (int j = 0; j < 2 * a; j++) {
            for (int i = 0; i < 2 * a; i++) {
                int x_pos = x_base + i;
                int y_pos = y_base + j;

                // Clamp coordinates to image bounds
                x_pos = max(0, min(x_pos, src_width - 1));
                y_pos = max(0, min(y_pos, src_height - 1));

                float weight_x = lanczos_weight(dx - (i - (a - 1)), a);
                float weight_y = lanczos_weight(dy - (j - (a - 1)), a);

                uint8_t pixel = src_y[y_pos * src_width + x_pos];
                sum += pixel * weight_x * weight_y;
            }
        }

        dst_y[dst_y_coord * dst_width + dst_x_coord] = (uint8_t)max(0, min((int)(sum + 0.5f), 255));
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

        int x_base = (int)floorf(src_chroma_x) - (a - 1);
        int y_base = (int)floorf(src_chroma_y) - (a - 1);

        float dx = src_chroma_x - floorf(src_chroma_x);
        float dy = src_chroma_y - floorf(src_chroma_y);

        // U component Lanczos interpolation (NV12: interleaved, U at even indices)
        float u_sum = 0.0f;
        for (int j = 0; j < 2 * a; j++) {
            for (int i = 0; i < 2 * a; i++) {
                int x_pos = x_base + i;
                int y_pos = y_base + j;

                x_pos = max(0, min(x_pos, chroma_src_width - 1));
                y_pos = max(0, min(y_pos, chroma_src_height - 1));

                float weight_x = lanczos_weight(dx - (i - (a - 1)), a);
                float weight_y = lanczos_weight(dy - (j - (a - 1)), a);

                uint8_t pixel = src_uv[y_pos * src_width + x_pos * 2];
                u_sum += pixel * weight_x * weight_y;
            }
        }

        // V component Lanczos interpolation (NV12: interleaved, V at odd indices)
        float v_sum = 0.0f;
        for (int j = 0; j < 2 * a; j++) {
            for (int i = 0; i < 2 * a; i++) {
                int x_pos = x_base + i;
                int y_pos = y_base + j;

                x_pos = max(0, min(x_pos, chroma_src_width - 1));
                y_pos = max(0, min(y_pos, chroma_src_height - 1));

                float weight_x = lanczos_weight(dx - (i - (a - 1)), a);
                float weight_y = lanczos_weight(dy - (j - (a - 1)), a);

                uint8_t pixel = src_uv[y_pos * src_width + x_pos * 2 + 1];
                v_sum += pixel * weight_x * weight_y;
            }
        }

        // Write interleaved UV to destination
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2] =
            (uint8_t)max(0, min((int)(u_sum + 0.5f), 255));
        dst_uv[chroma_dst_y * dst_width + chroma_dst_x * 2 + 1] =
            (uint8_t)max(0, min((int)(v_sum + 0.5f), 255));
    }
}

CUDAImageResizerLanczos::CUDAImageResizerLanczos(const std::shared_ptr<nvidia::NVidiaMemoryPool>& pool,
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

CUDAImageResizerLanczos::~CUDAImageResizerLanczos()
{
}

bool CUDAImageResizerLanczos::resizeNV12(uint8_t* src_nv12_buffer, uint8_t* dst_nv12_buffer,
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
    resize_nv12_kernel_lanczos<<<gridSize, blockSize>>>(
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