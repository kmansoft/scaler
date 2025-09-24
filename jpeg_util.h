#pragma once

#include <cstdint>
#include <cstdlib>

bool readJPEGToYUV420(const char* filename, uint8_t** yuv_buffer,
                      int* width, int* height,
                      size_t* y_offset, size_t* u_offset, size_t* v_offset);

bool encodeYUVToJPEG(const uint8_t* yuv_buffer, int width, int height,
                     size_t y_offset, size_t u_offset, size_t v_offset,
                     const char* output_file, int quality = 85);

void free_jpeg_memory(uint8_t* ptr);