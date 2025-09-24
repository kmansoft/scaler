#include "resizer_sw.h"

#include "image.h"

extern "C" {

#include "libswscale/swscale.h"

}

namespace
{

void std_free_func(uint8_t* ptr)
{
    std::free(ptr);
}

}

ResizerSW::ResizerSW(int src_width, int src_height,
                     int dst_width, int dst_height)
    : Resizer(src_width, src_height, dst_width, dst_height),
      src_width_(src_width), src_height_(src_height),
      dst_width_(dst_width), dst_height_(dst_height)
{
    sws_context_ = sws_getContext(src_width,
                                  src_height,
                                  AV_PIX_FMT_YUV420P,
                                  dst_width,
                                  dst_height,
                                  AV_PIX_FMT_YUV420P,
                                  SWS_BILINEAR,
                                  nullptr,
                                  nullptr,
                                  nullptr
        );
}

ResizerSW::~ResizerSW()
{
    if (sws_context_) {
        sws_freeContext(sws_context_);
    }
}

std::shared_ptr<Image> ResizerSW::resize_yv12(const std::shared_ptr<Image>& source)
{
    if (!sws_context_) {
        return {};
    }

    const uint8_t* src_plane[4] = {};
    int src_offset[4] = {};
    source->get_planes(src_plane, src_offset);

    int src_linesize[4] = {
        src_width_,
        src_width_ / 2,
        src_width_ / 2,
        0
    };

    const auto dst_size = Image::image_size(dst_width_, dst_height_);
    const auto dst_data = static_cast<uint8_t*>(malloc(dst_size));

    uint8_t* dst_plane[4] = {
        dst_data,
        dst_data + dst_width_ * dst_height_,
        dst_data + dst_width_ * dst_height_ + dst_width_ / 2 * dst_height_ / 2,
        nullptr,
    };
    int dst_linesize[4] = {
        dst_width_,
        dst_width_ / 2,
        dst_width_ / 2,
        0
    };

    int result = sws_scale(sws_context_,
                           src_plane,
                           src_linesize,
                           0,
                           src_height_,
                           dst_plane,
                           dst_linesize);
    if (result != dst_height_) {
        printf("Resize filter failed\n");
        free(dst_data);
        return {};
    }

    return std::make_shared<Image>(dst_width_, dst_height_, dst_data, std_free_func);
}