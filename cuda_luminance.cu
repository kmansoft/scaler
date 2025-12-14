#include "cuda_luminance.h"

#include <cstdio>

constexpr auto kBlockSizeFirst = 256u;
static_assert(kBlockSizeFirst <= 256u);

constexpr auto kBlockSizeSecond = 128;

// First kernel: Sum Y values within each block

__global__ void sumNV12_Y_pitched(
    const unsigned char* nv12Data, size_t pitch, unsigned int* blockSums, unsigned int width, unsigned int height)
{
    // Since our block size is <= 256, the max value is 256 * 255 which fits in 16 bits
    __shared__ unsigned short sharedSums[kBlockSizeFirst];

    const unsigned int tid = threadIdx.x;
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    const unsigned int totalPixels = width * height;

    // Each thread loads one Y value
    unsigned int localSum = 0;
    if (gid < totalPixels) {
        // Convert linear index to 2D coordinates
        const unsigned int y = gid / width;
        const unsigned int x = gid % width;

        // Access pitched memory: row * pitch + column
        localSum = nv12Data[y * pitch + x];
    }

    sharedSums[tid] = localSum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int stride = kBlockSizeFirst / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sharedSums[tid] += sharedSums[tid + stride];
        }
        __syncthreads();
    }

    // Thread 0 writes this block's sum to global memory
    if (tid == 0) {
        blockSums[blockIdx.x] = sharedSums[0];
    }
}

// Second kernel: Reduce the per-block sums to the final sum

__global__ void reduceBlockSums(const unsigned int* blockSums, unsigned int numBlocks, unsigned long long* finalSum)
{
    __shared__ unsigned int sharedSums[kBlockSizeSecond];

    const unsigned int tid = threadIdx.x;
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load block sum (or 0 if out of bounds)
    unsigned int localSum = 0;
    if (gid < numBlocks) {
        localSum = blockSums[gid];
    }
    sharedSums[tid] = localSum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int stride = kBlockSizeSecond / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sharedSums[tid] += sharedSums[tid + stride];
        }
        __syncthreads();
    }

    // Thread 0 of each block adds its result to the final sum using atomic operation
    if (tid == 0) {
        atomicAdd(finalSum, sharedSums[0]);
    }
}

CUDALuminanceState::~CUDALuminanceState()
{
    if (d_block_sums) {
        cudaFree(d_block_sums);
        d_block_sums = nullptr;
    }

    if (d_final_sum) {
        cudaFree(d_final_sum);
        d_final_sum = nullptr;
    }

    if (stream) {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

bool compute_total_cuda_luminance(CUDALuminanceState& state,
                                  uint64_t& out_luminance,
                                  const uint8_t* nv12,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t pitch)
{
    out_luminance = 0.0;

    if (width == 0 || height == 0 || pitch == 0) {
        return false;
    }

    // Create the stream
    if (state.stream == nullptr) {
        if (cudaStreamCreate(&state.stream) != cudaSuccess) {
            return false;
        }
    }

    // Update for new image size
    unsigned int totalPixels = width * height;

    if (state.width != width || state.height != height) {
        if (state.d_block_sums) {
            cudaFree(state.d_block_sums);
            state.d_block_sums = nullptr;
        }

        if (state.d_final_sum) {
            cudaFree(state.d_final_sum);
            state.d_final_sum = nullptr;
        }

        state.width = width;
        state.height = height;

        unsigned int gridSize = (totalPixels + kBlockSizeFirst - 1) / kBlockSizeFirst;

        if (cudaMalloc(&state.d_block_sums, gridSize * sizeof(unsigned int)) != cudaSuccess) {
            return false;
        }

        if (cudaMalloc(&state.d_final_sum, sizeof(unsigned long long)) != cudaSuccess) {
            return false;
        }
    }

    if (state.d_block_sums == nullptr || state.d_final_sum == nullptr) {
        return false;
    }

    // Initial state
    cudaMemset(state.d_final_sum, 0, sizeof(unsigned long long));

    // First reduction: sum Y values within blocks
    unsigned int firstGridSize = (totalPixels + kBlockSizeFirst - 1) / kBlockSizeFirst;
    sumNV12_Y_pitched<<<firstGridSize, kBlockSizeFirst, 0, state.stream>>>(
        nv12, pitch, state.d_block_sums, width, height);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // Second reduction: sum the block sums
    unsigned int secondGridSize = (firstGridSize + kBlockSizeSecond - 1) / kBlockSizeSecond;
    reduceBlockSums<<<secondGridSize, kBlockSizeSecond, 0, state.stream>>>(
        state.d_block_sums, firstGridSize, state.d_final_sum);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // Synchronize
    cudaStreamSynchronize(state.stream);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // Copy final result to host
    unsigned long long total_sum = 0;
    cudaMemcpy(&total_sum, state.d_final_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // And return
    out_luminance = total_sum;

    return true;
}
