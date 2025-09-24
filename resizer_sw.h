#pragma once

#include "resizer.h"

extern "C" {
struct SwsContext;
};

class ResizerSW final : public Resizer
{
public:
    ResizerSW(int src_width, int src_height,
              int dst_width, int dst_height,
              int type);
    ~ResizerSW() override;

    std::shared_ptr<Image> resize_yv12(const std::shared_ptr<Image>& source) override;

private:
    const int src_width_;
    const int src_height_;
    const int dst_width_;
    const int dst_height_;

    struct SwsContext* sws_context_;
};