#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace pixel_columns {
inline int64_t padded_channels(int64_t channels) {
  if (channels <= 0 || channels > std::numeric_limits<int64_t>::max() - 63)
    throw std::runtime_error("pixel channels overflow");
  return (channels + 63) / 64 * 64;
}
// A dense layer sees channel-major NCHW columns. Pixel DMA instead groups
// all channels of each pixel. The same bijection owns F and the inverse dW.
class Layout {
 public:
  Layout(int64_t channels, int64_t pixels) : channels_(channels), pixels_(pixels) {
    constexpr auto limit = std::numeric_limits<int64_t>::max();
    if (channels <= 0 || pixels <= 0 || channels > limit - 63)
      throw std::invalid_argument("pixel columns need positive bounded dimensions");
    padded_ = padded_channels(channels);
    if (pixels > limit / padded_)
      throw std::invalid_argument("pixel columns overflow their matrix extent");
  }
  int64_t channels() const { return channels_; }
  int64_t pixels() const { return pixels_; }
  int64_t logical_columns() const { return channels_ * pixels_; }
  int64_t physical_columns() const { return padded_ * pixels_; }
  std::optional<int64_t> original_column(int64_t physical) const {
    if (physical < 0 || physical >= physical_columns() || physical % padded_ >= channels_) return std::nullopt;
    return physical % padded_ * pixels_ + physical / padded_;
  }
  int64_t physical_column(int64_t original) const {
    if (original < 0 || original >= logical_columns())
      throw std::invalid_argument("pixel column is outside its original matrix");
    return original % pixels_ * padded_ + original / pixels_;
  }
  bool same(const Layout& other) const { return channels_ == other.channels_ && pixels_ == other.pixels_; }
 private:
  int64_t channels_, pixels_, padded_ = 0;
};
}  // namespace pixel_columns
