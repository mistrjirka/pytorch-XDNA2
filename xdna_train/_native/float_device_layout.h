#pragma once

#include "step_graph.h"
#include <cstddef>
#include <limits>
#include <optional>

// Logical layout only. This does not establish a device value or its owner.
namespace float_device_layout {
inline std::optional<size_t> compact_bytes(const step_graph::Tensor& view) {
  const size_t item = view.dtype=="Float" ? sizeof(float) : view.dtype=="BFloat16" ? sizeof(uint16_t) : 0;
  if (!view.xdna || !item || view.offset != 0 || !step_graph::contiguous(view))
    return std::nullopt;
  size_t count = 1;
  for (const auto size : view.sizes) {
    if (size <= 0 || size_t(size) > std::numeric_limits<size_t>::max() / count) return std::nullopt;
    count *= size_t(size);
  }
  if (count > std::numeric_limits<size_t>::max() / item) return std::nullopt;
  return count * item;
}
inline bool compact_whole(const step_graph::Tensor& view, size_t storage, size_t capacity) {
  const auto bytes=compact_bytes(view);
  return bytes && *bytes==storage && *bytes<=capacity;
}
inline std::optional<size_t> whole_bytes(const step_graph::Tensor& view) {
  return view.dtype=="Float" ? compact_bytes(view) : std::nullopt;
}
inline bool whole(const step_graph::Tensor& view, size_t storage_bytes, size_t allocation_bytes) {
  const auto bytes = whole_bytes(view);
  return bytes && *bytes == storage_bytes && *bytes <= allocation_bytes;
}
inline bool same_extent(const step_graph::Tensor& a, const step_graph::Tensor& b) {
  const auto x = whole_bytes(a), y = whole_bytes(b);
  return x && y && *x == *y;
}
} // namespace float_device_layout
