#pragma once
#include "fp32_fold.h"
#include <cmath>
#include <optional>

// Rank-zero device arithmetic in float_loss frames: a + b of two FP32
// scalars (alpha 1), and x / n with a BF16 result for an FP32 or BF16 scalar x
// and an exact integer n. Both follow torch's CPU arithmetic: one FP32
// rounding of the sum or quotient, then (for division) one BF16 rounding. The
// fold starts from +0, so (-0) + (-0) is +0 here; every other sum is exact
// IEEE addition.
namespace scalar_fold_plan {
enum class Kind { Add, Divide };
enum class Buffer { Input0, Input1, Partial, Result };
using Stage = fp32_fold::Stage<Buffer>;
struct Operation {
  Kind kind;
  bool bf16_input = false;               // a BF16 dividend widens exactly first
  std::optional<uint32_t> divisor;       // a Scalar argument; else the CPU operand's value
  std::optional<size_t> literal_producer;  // a catalogue literal fill uploaded after its event
};
inline std::optional<uint32_t> exact_divisor(double value) {
  if (!(value >= 1) || value > double(uint32_t(1) << 24) || value != std::floor(value)) return std::nullopt;
  return uint32_t(value);
}
inline std::vector<Stage> make(const Operation& op, uint32_t divisor) {
  std::vector<Stage> stages;
  const auto scalar_read = [](int64_t target) {
    row_copy::Plan read{4, fp32_fold::frame, {}};
    read.add(0, target, 4, 1, 4, 4);
    return read;
  };
  if (op.kind == Kind::Add) {
    if (op.bf16_input || divisor != 1) throw std::invalid_argument("scalar add requires two FP32 operands");
    Stage stage(1, Buffer::Result, 4);
    fp32_fold::fold_header(stage.header(0), 2, {1, false}, true);
    stage.reads.push_back({Buffer::Input0, scalar_read(fp32_fold::value_offset)});
    stage.reads.push_back({Buffer::Input1, scalar_read(fp32_fold::value_offset + 4)});
    stage.write.add(0, 0, 4, 1, 4, 4);
    stages.push_back(std::move(stage));
    return stages;
  }
  const fp32_fold::Finish finish{divisor, true};
  fp32_fold::check(finish);
  auto source = Buffer::Input0;
  if (op.bf16_input) {
    // Widen reads the scalar's first two bytes (the low half of word 64,
    // little endian) and writes its exact FP32 bits.
    Stage widen(1, Buffer::Partial, 4);
    auto* header = widen.header(0);
    header[0] = fp32_fold::widen_mode;
    header[1] = 1;
    widen.reads.push_back({Buffer::Input0, scalar_read(fp32_fold::value_offset)});
    widen.write.add(0, 0, 4, 1, 4, 4);
    stages.push_back(std::move(widen));
    source = Buffer::Partial;
  }
  fp32_fold::reduce(stages, 1, finish, source, Buffer::Partial, Buffer::Result);
  return stages;
}
}  // namespace scalar_fold_plan
