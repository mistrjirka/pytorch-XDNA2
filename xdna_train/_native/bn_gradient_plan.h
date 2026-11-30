#pragma once
#include "fp32_fold.h"

namespace bn_gradient_plan {
// One physical 64/128-channel coefficient block; odd logical tails need a
// different aligned publication and deliberately remain unsupported.
inline bool supported_saved_channels(int64_t channels) {
  return channels>0 && channels<=128 && !(channels&1);
}
inline bool needs_owned_coefficient(bool has_consumer, bool bn_stage, bool conv_source,
                                    int64_t channels, int64_t source_channels, bool saves_required) {
  return !has_consumer && bn_stage && conv_source && supported_saved_channels(channels) &&
      channels==source_channels && saves_required;
}
// The forward coefficient object holds exact mean/invstd in consecutive
// 64-channel pairs. The backward coefficient object uses the same slots.
inline constexpr size_t saved_offset = 1024, saved_pair_bytes = 512;
struct Chunk {
  size_t block, count;
  row_copy::Plan read, write;
};
inline Chunk chunk(size_t channels, size_t width, size_t object_bytes, size_t first, size_t output) {
  if (!channels || (channels & 1) || (width != 64 && width != 128) || first >= channels || first % 64 ||
      (output != 1 && output != 2))
    throw std::invalid_argument("unsupported BatchNorm gradient gather");
  const size_t block = first / width, local = (first % width) / 64;
  const size_t count = std::min(size_t(64), channels - first);
  row_copy::Plan read{2 * (width / 64) * object_bytes, fp32_fold::frame, {}};
  read.add((2 * local + 1) * object_bytes + (output == 1 ? 4096 : 4352), fp32_fold::value_offset,
           count * 4, 1, count * 4, count * 4);
  row_copy::Plan write{fp32_fold::frame, channels * 2, {}};
  write.add(0, first * 2, count * 2, 1, count * 2, count * 2);
  return {block, count, std::move(read), std::move(write)};
}
// Observable BF16 saves are distinct from the exact FP32 copy used by the
// backward coefficients. Both moves read the same forward-produced bytes.
inline Chunk saved_chunk(size_t channels, size_t object_bytes, size_t first, size_t output) {
  if (!channels || channels > 128 || (channels & 1) || first >= channels || first % 64 || (output != 1 && output != 2))
    throw std::invalid_argument("unsupported BatchNorm saved statistic gather");
  const size_t count = std::min(size_t(64),channels-first);
  row_copy::Plan read{object_bytes, fp32_fold::frame, {}};
  read.add(saved_offset + (first / 64) * saved_pair_bytes + (output - 1) * 64 * 4,
           fp32_fold::value_offset, count * 4, 1, count * 4, count * 4);
  row_copy::Plan write{fp32_fold::frame, channels * 2, {}};
  write.add(0, first * 2, count * 2, 1, count * 2, count * 2);
  return {0, count, std::move(read), std::move(write)};
}
// Widen per-64-channel narrow plans (chunk/saved_chunk) into one
// per-output plan. The read gathers every chunk contiguously into the
// narrow frames (chunk j at value_offset + (j % 2) * 256 FP32 bytes of
// frame j / 2), the loss converts the frames, and the write scatters each
// chunk from its frame slot ((j / 2) * frame + (j % 2) * 128 BF16 bytes) to
// its output offset. All chunks except a trailing partial fill their
// 64-value slot, so each frame's payload stays contiguous. No per-chunk
// fan-out; every chunk-varying offset lives in the widened spans.
// Bounds, named: one narrow task converts at most fp32_fold::values
// (128) values (float_loss_frame.h), so channels past 128 fold into
// ceil(count / 128) frames of ONE "n{frames}" loss stream. Chunks are
// 64-aligned and blocks 128-aligned, so both chunks of a frame lie in one
// source block; a many-block BatchNorm (ResNet's 256/512 channels) reads
// each block through its per-block base (block * source_bytes) inside one
// bound source allocation, which the caller must size over every block
// (chain_executor.inc's host_bn: one sum-B buffer, per-block views).
inline Chunk widen_narrow_plans(std::vector<Chunk> chunks) {
  if (chunks.empty()) throw std::invalid_argument("BatchNorm narrow has no 64-channel chunks");
  const size_t per_block = chunks.front().read.source_bytes;
  const size_t target_bytes = chunks.front().write.target_bytes;
  size_t total = 0, blocks = 0;
  for (const auto& chunk : chunks) {
    if (chunk.read.source_bytes != per_block || chunk.write.target_bytes != target_bytes)
      throw std::invalid_argument("widened BatchNorm narrow needs uniform plan allocations");
    blocks = std::max(blocks, chunk.block + 1);
    total += chunk.count;
  }
  const size_t frames = (total + fp32_fold::values - 1) / fp32_fold::values;
  Chunk widened{chunks.front().block, total,
      row_copy::Plan{blocks * per_block, frames * fp32_fold::frame, {}},
      row_copy::Plan{frames * fp32_fold::frame, target_bytes, {}}};
  for (size_t j = 0; j < chunks.size(); ++j) {
    const auto& chunk = chunks[j];
    const int64_t base = int64_t(chunk.block) * int64_t(per_block);
    // A 64-value chunk slot: FP32 payload (values/2 * 4 bytes) and BF16
    // drain (values/2 * 2 bytes); a frame's two slots stay contiguous.
    const int64_t value_slot = int64_t((j / 2) * fp32_fold::frame + fp32_fold::value_offset) +
        int64_t(j % 2) * int64_t(fp32_fold::values / 2) * 4;
    const int64_t byte_slot = int64_t((j / 2) * fp32_fold::frame) +
        int64_t(j % 2) * int64_t(fp32_fold::values / 2) * 2;
    for (const auto& span : chunk.read.copies)
      widened.read.add(span.source + base, value_slot, span.width, span.count, span.source_step, span.target_step);
    for (const auto& span : chunk.write.copies)
      widened.write.add(byte_slot, span.target, span.width, span.count, span.source_step, span.target_step);
  }
  return widened;
}
inline row_copy::Plan saved_to_backward(size_t channels, size_t object_bytes) {
  if (!channels || channels > 128 || (channels & 1))
    throw std::invalid_argument("unsupported BatchNorm saved statistic handoff");
  row_copy::Plan plan{object_bytes, object_bytes, {}};
  if(channels%64==0) {
    const size_t bytes=(channels/64)*saved_pair_bytes;
    plan.add(saved_offset,saved_offset,bytes,1,bytes,bytes);
    return plan;
  }
  for(size_t first=0;first<channels;first+=64) {
    const size_t count=std::min(size_t(64),channels-first),offset=saved_offset+(first/64)*saved_pair_bytes;
    for(size_t field=0;field<2;++field)
      plan.add(offset+field*256,offset+field*256,count*4,1,count*4,count*4);
  }
  return plan;
}
}
