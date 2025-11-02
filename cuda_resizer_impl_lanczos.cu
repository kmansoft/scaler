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
    cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
    uint8_t* dst_buffer,
    int src_width, int src_height,
    int dst_width, int dst_height,
    size_t dst_y_offset, size_t dst_uv_offset,
    size_t dst_pitch,
    float crop_offset_x, float crop_offset_y, float inv_scale)
{
    int dst_x_coord = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y_coord = blockIdx.y * blockDim.y + threadIdx.y;

    // Get destination plane pointers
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
                float x_pos = x_base + i + 0.5f;  // Add 0.5 for pixel center
                float y_pos = y_base + j + 0.5f;

                // Convert to normalized texture coordinates [0, 1]
                float tex_coord_x = x_pos / (float)src_width;
                float tex_coord_y = y_pos / (float)src_height;

                float weight_x = lanczos_weight(dx - (i - (a - 1)), a);
                float weight_y = lanczos_weight(dy - (j - (a - 1)), a);

                // Sample texture (returns normalized float in [0, 1])
                float pixel = tex2D<float>(tex_y, tex_coord_x, tex_coord_y);
                sum += pixel * 255.0f * weight_x * weight_y;
            }
        }

        dst_y[dst_y_coord * dst_pitch + dst_x_coord] = (uint8_t)max(0, min((int)(sum + 0.5f), 255));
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

        // Lanczos interpolation for UV components
        float u_sum = 0.0f;
        float v_sum = 0.0f;

        for (int j = 0; j < 2 * a; j++) {
            for (int i = 0; i < 2 * a; i++) {
                float x_pos = x_base + i + 0.5f;  // Add 0.5 for pixel center
                float y_pos = y_base + j + 0.5f;

                // Convert to normalized texture coordinates [0, 1]
                float tex_coord_x = x_pos / (float)chroma_src_width;
                float tex_coord_y = y_pos / (float)chroma_src_height;

                float weight_x = lanczos_weight(dx - (i - (a - 1)), a);
                float weight_y = lanczos_weight(dy - (j - (a - 1)), a);

                // Sample texture (returns float2 with U and V in [0, 1])
                float2 uv_pixel = tex2D<float2>(tex_uv, tex_coord_x, tex_coord_y);

                u_sum += uv_pixel.x * 255.0f * weight_x * weight_y;
                v_sum += uv_pixel.y * 255.0f * weight_x * weight_y;
            }
        }

        // Write interleaved UV to destination (using pitch)
        dst_uv[chroma_dst_y * dst_pitch + chroma_dst_x * 2] =
            (uint8_t)max(0, min((int)(u_sum + 0.5f), 255));
        dst_uv[chroma_dst_y * dst_pitch + chroma_dst_x * 2 + 1] =
            (uint8_t)max(0, min((int)(v_sum + 0.5f), 255));
    }
}

CUDAImageResizerLanczos::CUDAImageResizerLanczos(const std::shared_ptr<nvidia::NVidiaMemoryPool>& pool,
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

CUDAImageResizerLanczos::~CUDAImageResizerLanczos()
{
}

bool CUDAImageResizerLanczos::resizeNV12(cudaTextureObject_t tex_y, cudaTextureObject_t tex_uv,
                                         uint8_t* dst_nv12_buffer,
                                         int src_width, int src_height,
                                         int dst_width, int dst_height,
                                         cudaStream_t stream)
{
    if (dst_width > max_dst_width || dst_height > max_dst_height) {
        fprintf(stderr, "Buffer size exceeds allocated GPU memory\n");
        return false;
    }

    // Get pitch from the allocated buffer
    size_t dst_pitch = d_dst_buffer.pitch();

    // Calculate plane offsets
    size_t dst_y_offset = 0;
    size_t dst_uv_offset = dst_pitch * dst_height;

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

    // Launch resize kernel on the provided stream
    resize_nv12_kernel_lanczos<<<gridSize, blockSize, 0, stream>>>(
        tex_y,
        tex_uv,
        d_dst_buffer.uint8_ptr(),
        src_width,
        src_height,
        dst_width,
        dst_height,
        dst_y_offset,
        dst_uv_offset,
        dst_pitch,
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

    // Copy entire NV12 buffer (Y + UV) back to host with a single 2D copy
    // Total height = dst_height (Y plane) + dst_height/2 (UV plane)
    size_t total_height = dst_height + dst_height / 2;
    cuda_result = cudaMemcpy2DAsync(
        dst_nv12_buffer,
        dst_width,  // Host pitch (tightly packed)
        d_dst_buffer.void_ptr(),
        dst_pitch,  // Device pitch
        dst_width,  // Width in bytes
        total_height,  // Total height (Y + UV planes)
        cudaMemcpyDeviceToHost,
        stream
    );
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA memcpy to host failed: %s\n", cudaGetErrorString(cuda_result));
        return false;
    }

    // Wait for stream to complete
    cuda_result = cudaStreamSynchronize(stream);
    if (cuda_result != cudaSuccess) {
        fprintf(stderr, "CUDA stream synchronization failed: %s\n", cudaGetErrorString(cuda_result));
        return false;
    }

    return true;
}