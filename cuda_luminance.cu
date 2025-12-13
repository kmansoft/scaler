#include "cuda_luminance.h"

#include <cstdio>

constexpr auto kBlockSize = 256u;

// First kernel: Sum Y values within each block (pitched memory version)

__global__ void sumNV12_Y_pitched(
    const unsigned char* nv12Data, size_t pitch, unsigned int* blockSums, int width, int height)
{
    __shared__ unsigned int sharedSums[kBlockSize];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    int totalPixels = width * height;

    // Each thread loads one Y value
    unsigned int localSum = 0;
    if (gid < totalPixels) {
        // Convert linear index to 2D coordinates
        int y = gid / width;
        int x = gid % width;

        // Access pitched memory: row * pitch + column
        localSum = (unsigned int)nv12Data[y * pitch + x];
    }

    sharedSums[tid] = localSum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (int stride = 128; stride > 0; stride >>= 1) {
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

// Second kernel: Reduce the per-block sums to final sum

__global__ void reduceBlockSums(const unsigned int* blockSums, int numBlocks, unsigned long long* finalSum)
{
    __shared__ unsigned int sharedSums[kBlockSize];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load block sum (or 0 if out of bounds)
    unsigned int localSum = 0;
    if (gid < numBlocks) {
        localSum = blockSums[gid];
    }
    sharedSums[tid] = localSum;
    __syncthreads();

    // Parallel reduction
    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sharedSums[tid] += sharedSums[tid + stride];
        }
        __syncthreads();
    }

    // Thread 0 of each block adds its result to final sum using atomic operation
    if (tid == 0) {
        atomicAdd(finalSum, (unsigned long long)sharedSums[0]);
    }
}

CUDAImageLuminance::CUDAImageLuminance(size_t width, size_t height)
    : width_(width)
    , height_(height)
    , stream_(nullptr)
{
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        printf("Error creating CUDA stream\n");
        exit(1);
    }
}

CUDAImageLuminance::~CUDAImageLuminance()
{
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
}

uint64_t CUDAImageLuminance::total_luminance(const nvidia::NVidiaMemoryBlock& block) const
{
    if (width_ != block.width() || height_ != block.height()) {
        printf("Error: image size does not match\n");
        exit(1);
    }

    int totalPixels = width_ * height_;
    int gridSize = (totalPixels + kBlockSize - 1) / kBlockSize;

    // Allocate device memory for intermediate results
    unsigned int* d_blockSums;
    unsigned long long* d_finalSum;
    cudaMalloc(&d_blockSums, gridSize * sizeof(unsigned int));
    cudaMalloc(&d_finalSum, sizeof(unsigned long long));
    cudaMemset(d_finalSum, 0, sizeof(unsigned long long));

    const auto device_ptr = block.uint8_ptr();
    const auto pitch = block.pitch();

    // First reduction: sum Y values within blocks
    sumNV12_Y_pitched<<<gridSize, kBlockSize>>>(device_ptr, pitch, d_blockSums, width_, height_);

    // Second reduction: sum the block sums
    int secondGridSize = (gridSize + kBlockSize - 1) / kBlockSize;
    reduceBlockSums<<<secondGridSize, kBlockSize>>>(d_blockSums, gridSize, d_finalSum);

    // Copy final result to host
    unsigned long long total_sum = 0;
    cudaMemcpy(&total_sum, d_finalSum, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_blockSums);
    cudaFree(d_finalSum);

    return total_sum;
}
