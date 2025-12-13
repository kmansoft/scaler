#include "cuda_luminance.h"

#include <cstdio>

constexpr auto kBlockSize = 256u;

// First kernel: Sum Y values within each block

__global__ void sumNV12_Y_pitched(
    const unsigned char* nv12Data, size_t pitch, unsigned int* blockSums, unsigned int width, unsigned int height)
{
    __shared__ unsigned int sharedSums[kBlockSize];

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
    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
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
    __shared__ unsigned int sharedSums[kBlockSize];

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
    for (unsigned int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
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

CUDAImageLuminance::CUDAImageLuminance(size_t width, size_t height)
    : width_(width)
    , height_(height)
    , stream_(nullptr)
{
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        printf("Error creating CUDA stream\n");
        exit(1);
    }

    unsigned int totalPixels = width_ * height_;
    unsigned int gridSize = (totalPixels + kBlockSize - 1) / kBlockSize;

    if (cudaMalloc(&d_block_sums_, gridSize * sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&d_final_sum_, sizeof(unsigned long long)) != cudaSuccess) {
        printf("Error allocating CUDA memory\n");
        exit(1);
    }
}

CUDAImageLuminance::~CUDAImageLuminance()
{
    cudaFree(d_block_sums_);
    cudaFree(d_final_sum_);
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
}

uint64_t CUDAImageLuminance::total_luminance(const nvidia::NVidiaMemoryBlock& block) const
{
    if (width_ != block.width() || height_ != block.height()) {
        printf("Error: image size does not match\n");
        exit(1);
    }

    unsigned int totalPixels = width_ * height_;

    // Initial state
    cudaMemset(d_final_sum_, 0, sizeof(unsigned long long));

    const auto device_ptr = block.uint8_ptr();
    const auto pitch = block.pitch();

    // First reduction: sum Y values within blocks
    unsigned int firstGridSize = (totalPixels + kBlockSize - 1) / kBlockSize;
    sumNV12_Y_pitched<<<firstGridSize, kBlockSize, 0, stream_>>>(device_ptr, pitch, d_block_sums_, width_, height_);

    // Second reduction: sum the block sums
    unsigned int secondGridSize = (firstGridSize + kBlockSize - 1) / kBlockSize;
    reduceBlockSums<<<secondGridSize, kBlockSize, 0, stream_>>>(d_block_sums_, firstGridSize, d_final_sum_);

    // Synchronize
    cudaStreamSynchronize(stream_);

    // Copy final result to host
    unsigned long long total_sum = 0;
    cudaMemcpy(&total_sum, d_final_sum_, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    return total_sum;
}
