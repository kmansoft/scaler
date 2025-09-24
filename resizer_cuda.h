#pragma once

#include "resizer.h"

class ResizerCUDA final : public Resizer
{
public:
    ResizerCUDA(int src_width, int src_height,
                int dst_width, int dst_height);
    ~ResizerCUDA() override;

    std::shared_ptr<Image> resize_yv12(const std::shared_ptr<Image>& source) override;

private:
    int src_width_;
    int src_height_;
    int dst_width_;
    int dst_height_;
};