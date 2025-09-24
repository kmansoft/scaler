#include "resizer_cuda.h"

ResizerCUDA::ResizerCUDA(int src_width, int src_height,
                         int dst_width, int dst_height)
    : Resizer(src_width, src_height, dst_width, dst_height),
      src_width_(src_width), src_height_(src_height),
      dst_width_(dst_width), dst_height_(dst_height)
{

}

ResizerCUDA::~ResizerCUDA()
{
}

std::shared_ptr<Image> ResizerCUDA::resize_yv12(const std::shared_ptr<Image>& source)
{
    return {};
}