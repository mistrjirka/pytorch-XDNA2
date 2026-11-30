#pragma once

#include "dense_linear.h"

namespace dense_linear {

// The plain argument is an entire compact BF16 matrix or a stamped, single-strip
// raster (base is logical pixel (0,0), relative to the BO). Offsets/strides and
// extent are in BF16 elements. The binder must establish producer dependencies,
// word-aligned argument bases and non-aliasing. For odd compact element counts
// the final word's spare half must belong to the allocation, not another view.
// A raster inverse owns the logical pixels and their channel padding, but never
// touches spatial halo, storage margins or extra rows: the destination owner
// must establish zero spatial padding before publication.
class SampleStream {
  int64_t batch_, channels_, height_, width_, sample_channels_, wp_, row_stride_, block_stride_, base_, extent_;
  bool raster_;

  SampleStream(int64_t batch, int64_t channels, int64_t height, int64_t width, int64_t sample_channels,
               int64_t wp, int64_t row_stride, int64_t block_stride, int64_t base, int64_t extent,
               bool raster, bool inv, bool clean_halo)
      : batch_(batch), channels_(channels), height_(height), width_(width), sample_channels_(sample_channels),
        wp_(wp), row_stride_(row_stride), block_stride_(block_stride), base_(base), extent_(extent),
        raster_(raster), inverse(inv) {
    if (batch <= 0 || channels <= 0 || height <= 0 || width <= 0 || sample_channels <= 0 || sample_channels % 64)
      throw std::invalid_argument("invalid sample stream dimensions");
    const auto columns = raster ? layout_product(layout_product(height, width), round_up(channels, 64)) : channels;
    if (sample_channels < columns) throw std::invalid_argument("sample stream would truncate a logical column");
    if (raster) {
      if (wp != layout_sum(width, 2) || (row_stride != 64 && row_stride != 128) ||
          (row_stride == 64 && channels > 64) || block_stride < 0 || base < 0 || extent <= 0 ||
          ((base | extent | block_stride) & 1) || (inverse && !clean_halo))
        throw std::invalid_argument("sample stream needs a word-aligned canonical raster and clean inverse halo");
      const auto raster_rows = layout_product(batch, layout_product(layout_sum(height, 2), wp));
      const auto planes = ceil_div(channels, row_stride);
      if (planes > 1 && block_stride < layout_product(raster_rows, row_stride))
        throw std::invalid_argument("sample raster channel planes overlap");
      const auto last = layout_sum(layout_product(batch - 1, layout_sum(height, 2)), height - 1);
      const auto pixels = layout_sum(layout_product(last, wp), width);
      const auto end = layout_sum(layout_sum(base, layout_product(planes - 1, block_stride)),
                                  layout_product(pixels, row_stride));
      if (end > extent) throw std::invalid_argument("sample stream raster exceeds its BO");
    }
    (void)plain_bytes();
    (void)sample_bytes();
  }

  std::string describe(bool command) const {
    constexpr const char* fields[] = {"kind", "batch", "channels", "height", "width", "sample-channels", "wp",
                                     "row-stride", "block-stride", "base", "extent", "inverse"};
    const int64_t values[] = {raster_, batch_, channels_, height_, width_, sample_channels_, wp_, row_stride_,
                              block_stride_, base_, extent_, inverse};
    std::string out = command ? "" : "sample_stream";
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
      out += command ? std::string(i ? " --sample-stream-" : "--sample-stream-") + fields[i] + " " : "_";
      out += std::to_string(values[i]);
    }
    return out;
  }

 public:
  const bool inverse;

  static SampleStream compact(int64_t batch, int64_t channels, int64_t sample_channels, bool inverse) {
    return {batch, channels, 1, 1, sample_channels, 0, 0, 0, 0,
            round_up(layout_product(batch, channels), 2), false, inverse, false};
  }
  static SampleStream raster(int64_t batch, int64_t channels, int64_t height, int64_t width, int64_t sample_channels,
                             int64_t wp, int64_t row_stride, int64_t block_stride, int64_t base, int64_t extent,
                             bool inverse, bool clean_halo = false) {
    return {batch, channels, height, width, sample_channels, wp, row_stride, block_stride, base, extent,
            true, inverse, clean_halo};
  }
  int64_t plain_bytes() const { return layout_product(extent_, 2); }
  int64_t sample_bytes() const { return SampleRows{batch_, sample_channels_}.bytes(); }
  std::string key() const { return describe(false); }
  std::string args() const { return describe(true); }
};

}  // namespace dense_linear
