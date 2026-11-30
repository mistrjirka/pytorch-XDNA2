#pragma once

#include "window_inputs.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace row_padding {
// DMA broadcasts write real pixels only. Initialize their holes at allocation,
// like the existing head/tail clear ranges. No valid tensor element is touched.
// Whole channel chunks keep every clear range cache-line-disjoint from payloads.
class Plan {
 public:
  Plan(window_inputs::OutputBuffer output, int64_t batch, int64_t height, int64_t width, int64_t channels)
      : output_(std::move(output)), batch_(batch), height_(height), width_(width), channels_(channels) {
    const auto limit = std::numeric_limits<int64_t>::max();
    const auto& rows = output_.rows;
    if (batch <= 0 || height <= 0 || width <= 0 || channels <= 0 || channels % 64 ||
        height > limit - 2 || width > limit - 3 ||
        !window_inputs::output_buffer(rows, output_.blocks, output_.block_bytes, output_.lead, output_.written))
      throw std::invalid_argument("row padding needs a valid whole-chunk output grid");
    const int64_t stride = channels <= 64 ? 64 : 128;
    wp_ = width + 2;
    if (height + 2 > limit / wp_ || batch > limit / ((height + 2) * wp_) ||
        wp_ + 1 > limit / stride || rows.strips != 1 || rows.wp != wp_ ||
        rows.rows != batch * (height + 2) * wp_ || rows.row_stride != stride ||
        rows.margin != wp_ + 1 || rows.base != (wp_ + 1) * stride ||
        output_.block_bytes % 2 || uint64_t(rows.block_stride) != output_.block_bytes / 2 ||
        output_.blocks != uint64_t((channels - 1) / stride + 1))
      throw std::invalid_argument("row padding disagrees with its canonical row storage");
    const auto grid_bytes = window_inputs::rows_bytes(rows.rows, stride);
    if (!grid_bytes || *grid_bytes > output_.block_bytes || output_.written != *grid_bytes ||
        output_.lead != size_t(rows.base) * sizeof(uint16_t))
      throw std::invalid_argument("row padding needs exact logical-grid head/tail clear ranges");
    stride_ = stride;
    sample_rows_ = (height + 2) * wp_;
    row_bytes_ = size_t(stride) * sizeof(uint16_t);
  }

  template <class Emit>
  void for_each_range(Emit emit) const {
    for (size_t block = 0; block < output_.blocks; ++block) {
      const size_t base = block * output_.block_bytes;
      const int64_t real = std::min(stride_, channels_ - int64_t(block) * stride_);
      for (int64_t sample = 0; sample < batch_; ++sample) {
        const size_t first = base + size_t(sample * sample_rows_) * row_bytes_;
        emit(window_inputs::ByteRange{first, size_t(wp_) * row_bytes_});
        for (int64_t y = 1; y <= height_; ++y) {
          const size_t row = first + size_t(y * wp_) * row_bytes_;
          emit(window_inputs::ByteRange{row, row_bytes_});
          emit(window_inputs::ByteRange{row + size_t(wp_ - 1) * row_bytes_, row_bytes_});
          if (real < stride_)
            for (int64_t x = 1; x <= width_; ++x)
              emit(window_inputs::ByteRange{row + size_t(x) * row_bytes_ + size_t(real) * 2,
                                            size_t(stride_ - real) * 2});
        }
        emit(window_inputs::ByteRange{first + size_t((height_ + 1) * wp_) * row_bytes_, size_t(wp_) * row_bytes_});
      }
    }
  }

 private:
  window_inputs::OutputBuffer output_;
  int64_t batch_, height_, width_, channels_, wp_ = 0, stride_ = 0, sample_rows_ = 0;
  size_t row_bytes_ = 0;
};
}  // namespace row_padding
