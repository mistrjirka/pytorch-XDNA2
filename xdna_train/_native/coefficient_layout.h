#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../_designs/bn_affine_packet.h"

namespace coefficient_layout {
struct Placement {
  size_t source_block, buffer_block;
  uint64_t object_offset;
  bool save_statistics;

  uint64_t byte_offset(size_t object_bytes) const {
    if (!object_bytes || object_offset > std::numeric_limits<uint64_t>::max() / object_bytes)
      throw std::length_error("coefficient object offset overflows bytes");
    return object_offset * object_bytes;
  }
};
struct Plan {
  int64_t object_stride;
  std::vector<Placement> writes;
};

// Source blocks share a matrix input's chunk axis across all output buffers.
// Only its first output buffer writes the source block's saved-stat copy.
inline Plan matrix(int64_t source_blocks, int64_t chunks_per_block, int64_t output_blocks, int64_t stride) {
  if (source_blocks <= 0 || chunks_per_block <= 0 || output_blocks <= 0 || stride <= 0)
    throw std::invalid_argument("coefficient matrix layout needs positive extents");
  const auto limit = std::numeric_limits<int64_t>::max();
  if (source_blocks > limit / chunks_per_block || source_blocks * chunks_per_block > limit / stride ||
      uint64_t(source_blocks) > std::numeric_limits<size_t>::max() / uint64_t(output_blocks))
    throw std::length_error("coefficient matrix layout overflows");
  Plan plan{stride, {}};
  plan.writes.reserve(size_t(source_blocks) * size_t(output_blocks));
  for (int64_t source = 0; source < source_blocks; ++source)
    for (int64_t output = 0; output < output_blocks; ++output)
      plan.writes.push_back({size_t(source), size_t(output), uint64_t(source * chunks_per_block * stride), output == 0});
  return plan;
}

// Identity inputs interleave two prologue objects per channel chunk. Input
// slot 0/1 chooses one object, not an entire pair, in the matching block.
inline Plan identity(int64_t source_blocks, int64_t input_slot) {
  if (source_blocks <= 0 || input_slot < 0 || input_slot >= 2)
    throw std::invalid_argument("coefficient identity layout has invalid blocks or input slot");
  if (uint64_t(source_blocks) > std::numeric_limits<size_t>::max())
    throw std::length_error("coefficient identity layout overflows");
  Plan plan{2, {}};
  plan.writes.reserve(size_t(source_blocks));
  for (int64_t source = 0; source < source_blocks; ++source)
    plan.writes.push_back({size_t(source), size_t(source), uint64_t(input_slot), true});
  return plan;
}
// An owned coefficient has no downstream B-slot consumer, but the worker
// still drains one coefficient payload per active half. Keep those slots
// contiguous; the separately bound folded-affine and saved views are not here.
inline Plan owned_sink(int64_t source_blocks) {
  auto plan = identity(source_blocks, 0);
  plan.object_stride = 1;
  return plan;
}
inline size_t owned_sink_bytes(const Plan& plan, int64_t chunks, size_t object_bytes) {
  constexpr size_t payload_bytes = bn_affine_packet::half_bytes;
  if (plan.object_stride <= 0 || chunks <= 0 || !payload_bytes || payload_bytes > object_bytes)
    throw std::invalid_argument("coefficient sink has invalid storage geometry");
  const auto limit = (std::numeric_limits<size_t>::max() - payload_bytes) / object_bytes;
  if (uint64_t(chunks - 1) > limit / uint64_t(plan.object_stride))
    throw std::length_error("coefficient sink storage overflows");
  return size_t(chunks - 1) * uint64_t(plan.object_stride) * object_bytes + payload_bytes;
}
}  // namespace coefficient_layout
