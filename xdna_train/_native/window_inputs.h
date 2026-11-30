#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace window_inputs {

inline int64_t padded_channels(int64_t channels) {
  if(channels<=64) return 64;
  if(channels>std::numeric_limits<int64_t>::max()-127)
    throw std::overflow_error("window channel padding overflow");
  return (channels+127)/128*128;
}

struct StageRows {
  size_t stage;
  int64_t block;
  bool follows_output_block;
};
// dense_block: a dense (dX) input's fixed dY block of channels; unset, the
// block follows the output block at the stage's width (an identity pass).
struct TensorRows { size_t value; std::optional<int64_t> dense_block = std::nullopt; };
struct BufferRows { size_t value; };
using Source = std::variant<StageRows, TensorRows, BufferRows>;
enum class Weights { Dense, Identity };
struct Input {
  Source source;
  int64_t chunks, row_stride;
  Weights weights;
  bool prologue;
};
using Inputs = std::vector<Input>;

// A declaration can precede allocation. Its producer owns the stable slot,
// so binding must read that slot rather than retain a stale pointer snapshot.
template <typename T>
using ValueSlot = std::reference_wrapper<const std::shared_ptr<T>>;

template <typename T>
inline const std::shared_ptr<T>& bound_value(ValueSlot<T> slot) {
  if (!slot.get()) throw std::runtime_error("window source value is not bound");
  return slot.get();
}

template <typename T>
inline ValueSlot<T> value_slot(std::shared_ptr<T>& slot) {
  return std::cref(slot);
}
// BF16 element offsets describe a read without a BO, host pointer or sync.
struct RowStorage {
  int64_t strips, wp, rows, row_stride, block_stride, margin, base;
  size_t bytes;
};
struct EpilogueLayout {
  int64_t mask_stride, dot_stride;
  bool matches(int64_t mask, int64_t dot) const { return mask_stride == mask && dot_stride == dot; }
};
struct RowRead {
  int64_t wp, rows, channels, read_rows, block;
};

inline std::optional<size_t> read_offset(const RowStorage& storage, const RowRead& read) {
  if (storage.strips != 1 || storage.wp != read.wp || storage.rows != read.rows ||
      read.wp <= 0 || read.rows <= 0 || read.channels <= 0 || read.read_rows <= 0 || read.block < 0 ||
      storage.row_stride <= 0 || storage.block_stride < 0 || storage.margin < 0 || storage.base < 0)
    return std::nullopt;
  const bool blocked = storage.row_stride < read.channels;
  if (blocked && (storage.row_stride != 128 || read.channels % 128 || storage.block_stride <= 0))
    return std::nullopt;
  const uint64_t capacity = storage.bytes / sizeof(uint16_t);
  const uint64_t base = uint64_t(storage.base), stride = uint64_t(storage.row_stride);
  const uint64_t margin = uint64_t(storage.margin), block = uint64_t(read.block);
  const uint64_t block_stride = uint64_t(storage.block_stride);
  if (base > capacity || margin > base / stride) return std::nullopt;
  uint64_t offset = base - margin * stride;
  if (block) {
    if (!block_stride || block > (capacity - offset) / block_stride) return std::nullopt;
    offset += block * block_stride;
  }
  // Compare element extents before multiplying, including malformed metadata.
  if (uint64_t(read.read_rows) > (capacity - offset) / stride) return std::nullopt;
  return size_t(offset * sizeof(uint16_t));
}

inline std::optional<RowStorage> output_rows(int64_t wp, int64_t rows, int64_t row_stride,
                                              int64_t block_stride, size_t bytes) {
  if (wp <= 0 || wp == std::numeric_limits<int64_t>::max() || row_stride <= 0) return std::nullopt;
  const int64_t margin = wp + 1;
  if (margin > std::numeric_limits<int64_t>::max() / row_stride) return std::nullopt;
  RowStorage storage{1, wp, rows, row_stride, block_stride, margin, margin * row_stride, bytes};
  if (!read_offset(storage, {wp, rows, row_stride, rows, 0})) return std::nullopt;
  return storage;
}

inline std::optional<size_t> rows_bytes(int64_t rows, int64_t channels) {
  if (rows <= 0 || channels <= 0) return std::nullopt;
  const uint64_t limit = std::numeric_limits<size_t>::max() / sizeof(uint16_t);
  if (uint64_t(rows) > limit / uint64_t(channels)) return std::nullopt;
  return size_t(uint64_t(rows) * uint64_t(channels) * sizeof(uint16_t));
}

struct ByteRange { size_t offset, bytes; };
struct OutputBuffer {
  RowStorage rows;
  size_t blocks, block_bytes, lead, written;

  std::pair<ByteRange, ByteRange> clear_ranges(size_t block) const {
    if (block >= blocks) throw std::out_of_range("output block is outside its declaration");
    const size_t offset = block * block_bytes;
    return {{offset, lead}, {offset + written, block_bytes - written}};
  }
};

inline std::optional<OutputBuffer> output_buffer(const RowStorage& rows, size_t blocks, size_t block_bytes,
                                                 size_t lead, size_t written) {
  if (!blocks || !block_bytes || lead > written || written > block_bytes ||
      rows.bytes % block_bytes || rows.bytes / block_bytes != blocks)
    return std::nullopt;
  if (!read_offset(rows, {rows.wp, rows.rows, rows.row_stride, rows.rows, 0})) return std::nullopt;
  return OutputBuffer{rows, blocks, block_bytes, lead, written};
}

struct Layout {
  int64_t chunks = 0, dense_chunks = 0, identity_chunks = 0;
  size_t dense_objects = 0, identity_objects = 0;
  int64_t prologue_mask = 0;
  std::vector<std::pair<int64_t, int64_t>> sources;
  bool direct_dense = false;
};

// One source order drives stream arguments, weight slots and buffer binding.
// Preserve the current controller's class-wide prologue and dense-before-
// identity order. Per-term controllers can extend that contract later.
inline Layout layout(const Inputs& inputs) {
  if (inputs.empty()) throw std::invalid_argument("window stage needs input sources");
  Layout result;
  std::optional<bool> dense_prologue, identity_prologue;
  bool identity = false;
  for (const auto& input : inputs) {
    if (input.chunks <= 0 || input.row_stride <= 0)
      throw std::invalid_argument("window input needs positive chunks and row stride");
    const bool dense = input.weights == Weights::Dense;
    if (dense && identity) throw std::invalid_argument("dense window inputs must precede identity inputs");
    identity = identity || !dense;
    auto& prologue = dense ? dense_prologue : identity_prologue;
    if (prologue && *prologue != input.prologue)
      throw std::invalid_argument("window tap class needs one prologue policy");
    prologue = input.prologue;
    result.sources.emplace_back(input.chunks, input.row_stride);
    result.chunks += input.chunks;
    if (dense) {
      result.dense_chunks += input.chunks;
      result.dense_objects += size_t(input.chunks) * (input.prologue ? 10 : 9);
    } else {
      result.identity_chunks += input.chunks;
      result.identity_objects += size_t(input.chunks) * (input.prologue ? 2 : 1);
    }
  }
  result.prologue_mask = (dense_prologue.value_or(false) ? 1 : 0) | (identity_prologue.value_or(false) ? 2 : 0);
  result.direct_dense = inputs.size() == 1 && inputs[0].weights == Weights::Dense;
  return result;
}

}  // namespace window_inputs
