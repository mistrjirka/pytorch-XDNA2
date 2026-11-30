#pragma once
#include "allocation_version.h"
#include "step_graph.h"
#include <limits>
#include <memory>
#include <utility>

namespace dw_logical {
// L1 compactor frame × four queue entries × 256 passes, matching the design.
inline constexpr int64_t dense_scratch_bytes = (32 * 64 * 2) * 4 * (1 << 8);
// A publication is for an original output event, not an aliased read. A
// contiguous subread may independently bind a word envelope over this root.
struct EventOutput { size_t event, output; };
inline int64_t extent(const step_graph::Tensor& view) {
  if (!view.xdna || view.dtype != "BFloat16" || view.offset != 0 || !step_graph::contiguous(view))
    throw std::invalid_argument("logical dW drain requires an original contiguous BF16 output");
  int64_t values = 1;
  for (int64_t n : view.sizes) {
    if (n <= 0 || values > std::numeric_limits<int64_t>::max() / n)
      throw std::invalid_argument("invalid logical dW extent");
    values *= n;
  }
  if (values > std::numeric_limits<int64_t>::max() / 2 - 1)
    throw std::overflow_error("logical dW byte extent overflows");
  return values;
}
inline int64_t padded_bytes(int64_t values) { return ((values + 1) / 2) * 4; }

template<class Buffer>
struct Publication {
  EventOutput key;
  allocation_version::Stamp stamp;
  std::shared_ptr<Buffer> owner;
  uint64_t offset;
  step_graph::Tensor view;
  uint64_t bytes;

  Publication(EventOutput key, allocation_version::Stamp stamp, std::shared_ptr<Buffer> owner,
              uint64_t offset, step_graph::Tensor view)
      : key(key), stamp(std::move(stamp)), owner(std::move(owner)), offset(offset),
        view(std::move(view)), bytes(padded_bytes(extent(this->view))) {
    if (!this->owner || !this->owner->bo || offset % 4 || offset > this->owner->bytes ||
        bytes > this->owner->bytes - offset)
      throw std::invalid_argument("logical dW output does not own the final DMA word");
  }
  bool matches(EventOutput expected, const std::shared_ptr<const allocation_version::Identity>& id,
               uint64_t epoch) const {
    return key.event == expected.event && key.output == expected.output && stamp.matches(id, epoch);
  }
};
}  // namespace dw_logical
