#pragma once

#include <cstdint>
#include <cstdlib>

bool readJPEGToNV12(const char* filename, uint8_t** nv12_buffer,
                    uint32_t* width, uint32_t* height,
                    size_t* y_offset, size_t* uv_offset);

bool encodeNV12ToJPEG(const uint8_t* nv12_buffer, int width, int height,
                      size_t y_offset, size_t uv_offset,
                      const char* output_file, int quality = 85);

void free_image_memory(uint8_t* ptr);