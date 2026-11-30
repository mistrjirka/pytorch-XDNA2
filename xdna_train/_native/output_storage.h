#pragma once

#include "window_inputs.h"
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace output_storage {
// Singleton-axis strides do not participate in an element's byte address.
// Other axes must match exactly, including noncontiguous layouts.
template <class Sizes, class Left, class Right>
bool same_element_offsets(const Sizes& sizes, const Left& left, const Right& right) {
  if (sizes.size() != left.size() || sizes.size() != right.size()) return false;
  bool empty = false;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] < 0) return false;
    empty |= sizes[i] == 0;
  }
  if (empty) return true;
  for (size_t i = 0; i < sizes.size(); ++i)
    if (sizes[i] != 1 && left[i] != right[i]) return false;
  return true;
}

struct Region {
  size_t offset;
  window_inputs::OutputBuffer output;

  std::pair<window_inputs::ByteRange, window_inputs::ByteRange>
  clear_ranges(size_t block) const {
    auto ranges = output.clear_ranges(block);
    ranges.first.offset += offset;
    ranges.second.offset += offset;
    return ranges;
  }
};

// Logical row extents stay separate from the parent allocation. Otherwise a
// second result can silently enlarge the first result's published row view.
class Plan {
  Region first_;
  std::vector<Region> additional_;
  size_t bytes_;

  static void validate(const window_inputs::OutputBuffer &output) {
    if (!window_inputs::output_buffer(output.rows, output.blocks,
                                      output.block_bytes, output.lead,
                                      output.written))
      throw std::invalid_argument("invalid output storage region");
  }

public:
  explicit Plan(const window_inputs::OutputBuffer &first,
                const std::vector<window_inputs::OutputBuffer> &additional = {})
      : first_{0, first}, bytes_(first.rows.bytes) {
    validate(first);
    additional_.reserve(additional.size());
    for (const auto &output : additional) {
      validate(output);
      // Separate subviews on cache-line boundaries. Head/tail preparation of
      // one output must not share a host cache line with another output.
      constexpr size_t alignment = 64;
      const size_t limit = std::numeric_limits<size_t>::max();
      if (bytes_ > limit - (alignment - 1))
        throw std::overflow_error(
            "output storage alignment exceeds address space");
      const size_t offset = (bytes_ + alignment - 1) & ~(alignment - 1);
      if (output.rows.bytes > limit - offset)
        throw std::overflow_error("output storage exceeds address space");
      additional_.push_back({offset, output});
      bytes_ = offset + output.rows.bytes;
    }
  }

  const Region &first() const { return first_; }
  const std::vector<Region> &additional() const { return additional_; }
  size_t bytes() const { return bytes_; }
};

template <class Buffer> struct Allocation {
  std::shared_ptr<Buffer> parent, first;
  std::vector<std::shared_ptr<Buffer>> additional;

  const std::shared_ptr<Buffer> &at(size_t index) const {
    return index == 0 ? first : additional.at(index - 1);
  }
};

// Reserve bookkeeping before device allocation. Publish no result until all
// preparation and views succeed. make_view must retain its parent owner.
template <class Buffer, class Allocate, class Prepare, class MakeView>
Allocation<Buffer> allocate(const Plan &plan, Allocate allocate_parent,
                            Prepare prepare_region, MakeView make_view) {
  Allocation<Buffer> result;
  result.additional.reserve(plan.additional().size());
  result.parent = allocate_parent(plan.bytes());
  if (!result.parent || result.parent->bytes < plan.bytes())
    throw std::runtime_error("output allocator returned insufficient storage");
  prepare_region(result.parent, plan.first());
  for (const auto &region : plan.additional())
    prepare_region(result.parent, region);
  auto view = [&](const Region &region) {
    auto value =
        make_view(result.parent, region.offset, region.output.rows.bytes);
    if (!value || value->bytes != region.output.rows.bytes)
      throw std::runtime_error(
          "output view does not match its declared extent");
    return value;
  };
  // Keep the existing single-output object and BO identity, with no subview
  // or vector allocation on that path.
  result.first =
      plan.additional().empty() && result.parent->bytes == plan.bytes()
          ? result.parent
          : view(plan.first());
  for (const auto &region : plan.additional())
    result.additional.push_back(view(region));
  return result;
}
} // namespace output_storage
