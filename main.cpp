#include "jpeg_util.h"
#include "resizer_cuda.h"
#include "resizer_sw.h"
#include "image.h"

#include <cstdio>

void write_output(const std::shared_ptr<Image>& image)
{
    const uint8_t* plane[4];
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
    if (argc != 2) {
        printf("Usage: scalertest input_jpeg\n");
        return 1;
    }

    // Read input file
    uint8_t* yuv_buffer = nullptr;
    int width = 0, height = 0;
    size_t y_offset = 0, u_offset = 0, v_offset = 0;

    if (!readJPEGToYUV420(argv[1], &yuv_buffer, &width, &height, &y_offset, &u_offset, &v_offset)) {
        printf("Error reading input image\n");
        return 1;
    }

    printf("Read input image: width=%d, height=%d\n", width, height);

    // Resize
    const auto source = std::make_shared<Image>(width, height, yuv_buffer, free_jpeg_memory);
    // const auto resizer = std::make_shared<ResizerSW>(width, height, 1280, 720);
    //
    // const auto dest = resizer->resize_yv12(source);
    // if (!dest) {
    //     exit(1);
    // }

    // Write output file
    write_output(source);

    return 0;
}