#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace window_inputs {

struct StageRows {
  size_t stage;
  int64_t block;
  bool follows_output_block;
};
struct TensorRows { size_t value; };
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
