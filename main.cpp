#include "jpeg_util.h"
#include "resizer_cuda.h"
#include "resizer_sw.h"
#include "image.h"

#include <chrono>
#include <cstdio>
#include <string>

extern "C" {

#include "libswscale/swscale.h"

}

std::vector<std::shared_ptr<Image>> g_image_list;

void write_output(const std::shared_ptr<Image>& image)
{
    uint8_t* plane[4];
    int offset[4];
    image->get_planes(plane, offset);

    if (!encodeYUVToJPEG(plane[0],
                         image->get_width(),
                         image->get_height(),
                         offset[0],
                         offset[1],
                         offset[2],
                         "output.jpeg")) {
        printf("Error writing output image\n");
        exit(1);
    }
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        printf("Usage: scalertest type input_jpeg\n");
        return 1;
    }

    const std::string resizer_type = argv[1];
    const auto source_file = argv[2];

    // Read input file
    uint8_t* yuv_buffer = nullptr;
    int width = 0, height = 0;
    size_t y_offset = 0, u_offset = 0, v_offset = 0;

    if (!readJPEGToYUV420(source_file, &yuv_buffer, &width, &height, &y_offset, &u_offset, &v_offset)) {
        printf("Error reading input image\n");
        return 1;
    }

    printf("Read input image: width=%d, height=%d\n", width, height);

    // Resize
    const auto source = std::make_shared<Image>(width, height, yuv_buffer, free_jpeg_memory);
    std::shared_ptr<Resizer> resizer;

    if (resizer_type == "sw_bilinear") {
        std::printf("Using SW resizer with BILINEAR filtering\n");
        resizer = std::make_shared<ResizerSW>(width, height, 1280, 720, SWS_BILINEAR);
    } else if (resizer_type == "sw_bicubic") {
        std::printf("Using SW resizer with BICUBIC filtering\n");
        resizer = std::make_shared<ResizerSW>(width, height, 1280, 720, SWS_BICUBIC);
    } else if (resizer_type == "cuda") {
        std::printf("Using CUDA resizer\n");
        resizer = std::make_shared<ResizerCUDA>(width, height, 1280, 720);
    } else {
        std::printf("Unknown resizer type: %s\n", resizer_type.c_str());
        return 1;
    }

    const auto kIterationCount = 1000;
    const auto ms0 = std::chrono::steady_clock::now();

    for (int i = 0; i < kIterationCount; i++) {
        const auto dest = resizer->resize_yv12(source);
        if (!dest) {
            exit(1);
        }

        g_image_list.push_back(dest);

        if (i == 0 && false) {
            write_output(dest);
        }
    }

    const auto ms1 = std::chrono::steady_clock::now();

    const auto time_taken_usec = std::chrono::duration_cast<std::chrono::microseconds>(ms1 - ms0).count();
    const auto time_per_usec = time_taken_usec / kIterationCount;

    std::printf("Time total for %d iterations: %.2f\n", kIterationCount, time_taken_usec / 1000.0);
    std::printf("Time per iteration: %.2f ms\n", time_per_usec / 1000.0);

    return 0;
}