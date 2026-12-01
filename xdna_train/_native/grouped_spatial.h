#pragma once

#include "window_inputs.h"
#include <array>
#include <optional>
#include <string>

namespace grouped_spatial {
// One bounded raster tile per column, with four logical row shards. These
// limits describe this profile's staging envelope, not the PyTorch op.
inline constexpr int64_t kMaxAxis = 32, kKernel = 3, kPadding = 1;
inline constexpr int64_t kDepthwiseLanes = 16, kGroupedLanes = 8, kColumns = 8, kShards = 4;
enum class Pass { Forward, InputGradient, WeightGradient };
struct Geometry {
  int64_t height, width, channels, groups, stride;
  bool depthwise() const { return channels == groups; }
  int64_t lanes() const { return depthwise() ? kDepthwiseLanes : kGroupedLanes; }
  int64_t cohorts() const { return channels / lanes(); }
  int64_t out_height() const { return (height - 1) / stride + 1; }
  int64_t out_width() const { return (width - 1) / stride + 1; }
  int64_t weights_per_cohort() const { return lanes() * (depthwise() ? 1 : kGroupedLanes) * kKernel * kKernel; }
  bool admits() const {
    if (height <= 0 || width <= 0 || height > kMaxAxis || width > kMaxAxis || groups <= 1 || channels <= 0 ||
        channels > kColumns * kDepthwiseLanes || (stride != 1 && stride != 2)) return false;
    if (!depthwise() && channels != groups * kGroupedLanes) return false;
    return channels % lanes() == 0 && out_height() >= kShards;
  }
  std::array<int64_t,4> weight() const {
    return {channels, depthwise() ? 1 : kGroupedLanes,kKernel,kKernel};
  }
  std::string family(Pass pass) const {
    if (pass == Pass::WeightGradient) return depthwise() ? "depthwise_dw" : "grouped_dw";
    return depthwise() ? "depthwise_window" : "grouped_window";
  }
};

inline std::optional<size_t> raster_offset(const window_inputs::RowStorage& rows,
                                          int64_t height,int64_t width,int64_t channels) {
  // Match exact, single-plane guarded raster layout; partial channels may
  // not grant authority to access another channel plane of this allocation.
  const auto count=(height+2)*(width+2);
  if ((rows.row_stride != 64 && rows.row_stride != 128) || channels > rows.row_stride || rows.margin != width+3)
    return std::nullopt;
  return window_inputs::read_offset(rows,{width+2,count,channels,count,0});
}
} // namespace grouped_spatial
