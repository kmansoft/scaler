#include "cuda_luminance.h"
#include "image.h"
#include "jpeg_util.h"
#include "resizer_cuda.h"
#include "resizer_sw.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <emmintrin.h>
#include <string>

extern "C" {

#include "libswscale/swscale.h"
}

std::vector<std::shared_ptr<Image>> g_image_list;

void write_output(const std::shared_ptr<Image>& image, const char* filename)
{
    uint8_t* plane[4];
    int offset[4];
    image->get_planes(plane, offset);

    if (!encodeNV12ToJPEG(plane[0], image->get_width(), image->get_height(), offset[0], offset[1], filename)) {
        printf("Error writing output image\n");
        exit(1);
    }
}

void usage_and_exit()
{
    printf("Usage: scalertest [-w] [-h] type input_jpeg\n");
    exit(1);
}

uint64_t compute_total_luminance_sw_naive(const uint8_t* nv12_buffer, uint32_t width, uint32_t height, uint32_t pitch)
{
    uint64_t total = 0;

    for (auto y = 0u; y < height; y++) {
        const uint8_t* row = nv12_buffer + y * pitch;
        for (auto x = 0u; x < width; x++) {
            total += row[x];
        }
    }

    return total;
}

void test_total_luminance_sw_naive(const uint8_t* nv12_buffer, uint32_t width, uint32_t height, uint32_t pitch)
{
    const auto total = compute_total_luminance_sw_naive(nv12_buffer, width, height, pitch);
    const auto average = static_cast<double>(total) / (width * height);
    printf("Luminance (SW naive): total = %" PRIu64 ", average = %.2f"
           "\n",
           total,
           average);

    constexpr auto kIterationCount = 1000u;
    const auto ms0 = std::chrono::steady_clock::now();

    uint64_t total_total = 0;
    for (unsigned i = 0; i < kIterationCount; i++) {
        total_total += compute_total_luminance_sw_naive(nv12_buffer, width, height, pitch);
    }
    const auto ms1 = std::chrono::steady_clock::now();
    const auto ms_per_iter =
        std::chrono::duration_cast<std::chrono::microseconds>(ms1 - ms0).count() / (kIterationCount * 1000.0);

    printf("Time per iteration: %.2f ms\n", ms_per_iter);
}

uint64_t compute_total_luminance_sw_sse(const uint8_t* nv12_buffer, uint32_t width, uint32_t height, uint32_t pitch)
{
    uint64_t total = 0;

    // SSE2 - process 16 pixels at a time using SIMD
    __m128i zero = _mm_setzero_si128();
    __m128i sum = _mm_setzero_si128();

    const auto simd_width = width - width % 16;

    for (auto y = 0u; y < height; y++) {
        const uint8_t* row = nv12_buffer + y * pitch;

        // Process 16 pixels at a time with SSE
        for (auto x = 0u; x < simd_width; x += 16) {
            // Load 16 uint8_t pixels
            __m128i pixels = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + x));
            // Sum of Absolute Differences against zero = sum of bytes
            // This produces two 64-bit sums (lower 8 bytes, upper 8 bytes)
            __m128i sad = _mm_sad_epu8(pixels, zero);
            sum = _mm_add_epi64(sum, sad);
        }

        // Handle remaining pixels in this row with scalar code
        for (auto x = simd_width; x < width; x++) {
            total += row[x];
        }
    }

    // Extract the two 64-bit sums from the SSE register
    uint64_t sse_sum[2];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(sse_sum), sum);
    total += sse_sum[0] + sse_sum[1];

    return total;
}

void test_total_luminance_sw_sse(const uint8_t* nv12_buffer, uint32_t width, uint32_t height, uint32_t pitch)
{
    const auto total = compute_total_luminance_sw_sse(nv12_buffer, width, height, pitch);
    const auto average = static_cast<double>(total) / (width * height);
    printf("Luminance (SW SSE): total = %" PRIu64 ", average = %.2f"
           "\n",
           total,
           average);

    constexpr auto kIterationCount = 1000u;
    const auto ms0 = std::chrono::steady_clock::now();

    uint64_t total_total = 0;
    for (unsigned i = 0; i < kIterationCount; i++) {
        total_total += compute_total_luminance_sw_sse(nv12_buffer, width, height, pitch);
    }
    const auto ms1 = std::chrono::steady_clock::now();
    const auto ms_per_iter =
        std::chrono::duration_cast<std::chrono::microseconds>(ms1 - ms0).count() / (kIterationCount * 1000.0);

    printf("Time per iteration: %.2f ms\n", ms_per_iter);
}

uint64_t compute_total_luminance_cuda(CUDALuminanceState& state, const nvidia::NVidiaMemoryBlock& block)
{

    uint64_t total = 0;
    if (!compute_total_cuda_luminance(state, total, block.uint8_ptr(), block.width(), block.height(), block.pitch())) {
        printf("Failed to compute total CUDA luminance");
    }
    return total;
}

void test_total_luminance_cuda(const nvidia::NVidiaMemoryBlock& block)
{
    CUDALuminanceState state;

    const auto width = block.width();
    const auto height = block.height();
    const auto total = compute_total_luminance_cuda(state, block);
    const auto average = static_cast<double>(total) / (width * height);
    printf("Luminance (CUDA): total = %" PRIu64 ", average = %.2f"
           "\n",
           total,
           average);

    constexpr auto kIterationCount = 1000u;
    const auto ms0 = std::chrono::steady_clock::now();

    uint64_t total_total = 0;
    for (unsigned i = 0; i < kIterationCount; i++) {
        const auto total_now = compute_total_luminance_cuda(state, block);
        if (total != total_now) {
            printf("Error computing luminance with CUDA\n");
            exit(1);
        }
        total_total += total_now;
    }
    const auto ms1 = std::chrono::steady_clock::now();
    const auto ms_per_iter =
        std::chrono::duration_cast<std::chrono::microseconds>(ms1 - ms0).count() / (kIterationCount * 1000.0);

    printf("Time per iteration: %.2f ms\n", ms_per_iter);
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
    }

    bool reduce_width = false;
    bool reduce_height = false;
    std::string resizer_type;
    std::string source_file;

    for (int i = 1; i < argc; i += 1) {
        const auto arg = argv[i];
        if (arg && arg[0]) {
            if (arg[0] == '-') {
                if (std::strcmp(arg, "-w") == 0) {
                    reduce_width = true;
                } else if (std::strcmp(arg, "-h") == 0) {
                    reduce_height = true;
                } else {
                    usage_and_exit();
                }
            } else if (resizer_type.empty()) {
                resizer_type = arg;
            } else if (source_file.empty()) {
                source_file = arg;
            } else {
                usage_and_exit();
            }
        }
    }

    if (resizer_type.empty() || source_file.empty()) {
        usage_and_exit();
    }

    // Read input file
    uint8_t* nv12_buffer = nullptr;
    uint32_t width = 0, height = 0;
    size_t y_offset = 0, uv_offset = 0;

    if (!readJPEGToNV12(source_file.c_str(), &nv12_buffer, &width, &height, &y_offset, &uv_offset)) {
        printf("Error reading input image\n");
        return 1;
    }

    printf("Read input image: width=%d, height=%d\n", width, height);

    // Resize
    const auto source = std::make_shared<Image>(width, height, nv12_buffer, free_image_memory);
    std::shared_ptr<Resizer> resizer;

    write_output(source, "source.jpeg");

    int output_width = 1280;
    int output_height = 720;

    if (reduce_width) {
        output_width = 1024;
        printf("Reducing output width to %d\n", output_width);
    }
    if (reduce_height) {
        output_height = 480;
        printf("Reducing output height to %d\n", output_height);
    }

    if (resizer_type == "sw_bilinear") {
        std::printf("Using SW resizer with BILINEAR filtering\n");
        resizer = std::make_shared<ResizerSW>(width, height, output_width, output_height, SWS_BILINEAR);
    } else if (resizer_type == "sw_bicubic") {
        std::printf("Using SW resizer with BICUBIC filtering\n");
        resizer = std::make_shared<ResizerSW>(width, height, output_width, output_height, SWS_BICUBIC);
    } else if (resizer_type == "sw_lanczos") {
        std::printf("Using SW resizer with BICUBIC filtering\n");
        resizer = std::make_shared<ResizerSW>(width, height, output_width, output_height, SWS_LANCZOS);
    } else if (resizer_type == "cuda_bilinear") {
        std::printf("Using CUDA resizer with BILINEAR filtering\n");
        resizer =
            std::make_shared<ResizerCUDA>(width, height, output_width, output_height, ResizerCUDA::Algo::kBilinear);
    } else if (resizer_type == "cuda_bicubic") {
        std::printf("Using CUDA resizer with BICIBIC filtering\n");
        resizer =
            std::make_shared<ResizerCUDA>(width, height, output_width, output_height, ResizerCUDA::Algo::kBicubic);
    } else if (resizer_type == "cuda_lanczos") {
        std::printf("Using CUDA resizer with LANCZOS filtering\n");
        resizer =
            std::make_shared<ResizerCUDA>(width, height, output_width, output_height, ResizerCUDA::Algo::kLanczos);
    } else {
        std::printf("Unknown resizer type: %s\n", resizer_type.c_str());
        return 1;
    }

    // Test resizing
    const auto kIterationCount = 1000;
    const auto ms0 = std::chrono::steady_clock::now();

    for (int i = 0; i < kIterationCount; i++) {
        const auto dest = resizer->resize_nv12(source);
        if (!dest) {
            exit(1);
        }

        g_image_list.push_back(dest);
    }

    const auto ms1 = std::chrono::steady_clock::now();

    const auto time_taken_usec =
        static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(ms1 - ms0).count());
    const auto time_per_usec = time_taken_usec / kIterationCount;

    std::printf("Resize: total for %d iterations: %.2f ms\n", kIterationCount, time_taken_usec / 1000.0);
    std::printf("Time per iteration: %.2f ms\n", time_per_usec / 1000.0);

    {
        const auto dest = resizer->resize_nv12(source);
        if (!dest) {
            exit(1);
        }

        g_image_list.push_back(dest);
        write_output(dest, "output.jpeg");
    }

    // Test total luminance in software, naive

    test_total_luminance_sw_naive(nv12_buffer, width, height, width);

    // Test total luminance in software, with SSE

    test_total_luminance_sw_sse(nv12_buffer, width, height, width);

    // Test total luminance using cuda

    if (ResizerCUDA::is_enabled()) {
        test_total_luminance_cuda(source->get_image_cuda()->get_block());
    }

    return 0;
}