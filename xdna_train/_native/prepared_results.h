#pragma once

#include "step_graph.h"
#include <type_traits>

namespace prepared_results {
// This covers an entire logical storage, not an arbitrary contiguous subview.
// Spare BO capacity is harmless. Spare logical storage needs a view-write protocol.
inline bool whole_reshape_alias(const step_graph::Tensor& source, const step_graph::Tensor& target,
                        size_t storage_bytes, size_t allocation_bytes) {
  if (!source.xdna || !target.xdna || source.dtype != "BFloat16" || target.dtype != source.dtype ||
      source.sizes.size() != 4 || source.offset != 0 || target.offset != 0 ||
      !step_graph::contiguous(source) || !step_graph::contiguous(target)) return false;
  const bool image = source.sizes == target.sizes && source.strides == target.strides;
  const bool matrix = target.sizes.size() == 2 && source.sizes[2] == 1 && source.sizes[3] == 1 &&
      target.sizes[0] == source.sizes[0] && target.sizes[1] == source.sizes[1];
  if (!image && !matrix && target.sizes.size() != 1) return false;
  size_t bytes = sizeof(uint16_t);
  for (const int64_t count : source.sizes) {
    if (count <= 0 || uint64_t(count) > std::numeric_limits<size_t>::max() / bytes) return false;
    bytes *= size_t(count);
  }
  if (target.sizes.size() == 1 && (target.sizes[0] <= 0 ||
      uint64_t(target.sizes[0]) != bytes / sizeof(uint16_t))) return false;
  return bytes == storage_bytes && bytes <= allocation_bytes;
}

inline bool whole_alias(const step_graph::Tensor& source, const step_graph::Tensor& target,
                        size_t storage_bytes, size_t allocation_bytes) {
  return source.sizes == target.sizes && source.strides == target.strides &&
      whole_reshape_alias(source,target,storage_bytes,allocation_bytes);
}

// A producer may finish before its logical output event. Validate every target
// before preserving old readers, then publish in result order at that event.
// The caller owns targets through publication and owns failure cleanup.
template <class Entries, class Validate, class Preserve, class Recheck, class Publish>
void publish_at_event(Entries& entries, Validate&& validate, Preserve&& preserve, Recheck&& recheck, Publish&& publish) {
  using Target = std::decay_t<decltype(validate(size_t{}, entries.front()))>;
  std::vector<Target> targets;
  targets.reserve(entries.size());
  for (size_t output = 0; output < entries.size(); ++output) targets.push_back(validate(output, entries[output]));
  for (auto& target : targets) preserve(target);
  for (auto& target : targets) recheck(target);
  for (size_t output = 0; output < entries.size(); ++output) publish(targets[output], std::move(entries[output]));
}
}  // namespace prepared_results
