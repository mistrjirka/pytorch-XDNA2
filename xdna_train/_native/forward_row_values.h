#pragma once

#include "window_inputs.h"
#include <cstddef>
#include <optional>
#include <variant>

namespace forward_row_values {
struct Identity {};
struct Coefficients { size_t stage; };
struct Activation { float slope; };
struct ActivatedCoefficients { size_t stage; float slope; };
struct Value {
  size_t producer;
  window_inputs::RowStorage rows;
  size_t blocks;
  std::variant<Identity, Coefficients, Activation, ActivatedCoefficients> transform;
  // Several results of one producer can have identical geometry but different bits.
  size_t output = 0;
};
struct InputLayout {
  int64_t row_stride = 0;
  size_t blocks = 0;
  bool operator==(const InputLayout& other) const { return row_stride == other.row_stride && blocks == other.blocks; }
};
struct Argument { size_t node, operand; };
struct PreparedInput { size_t stage; };
using Source = std::variant<Argument, PreparedInput, Value>;

inline std::optional<Value> coefficients(Value source, size_t stage) {
  if (!std::holds_alternative<Identity>(source.transform)) return std::nullopt;
  source.transform = Coefficients{stage};
  return source;
}
inline std::optional<Value> activation(Value source, float slope) {
  if (std::holds_alternative<Identity>(source.transform)) source.transform = Activation{slope};
  else if (const auto* coefficients = std::get_if<Coefficients>(&source.transform))
    source.transform = ActivatedCoefficients{coefficients->stage, slope};
  else return std::nullopt;
  return source;
}
inline std::optional<size_t> coefficient_stage(const Value& source) {
  if (const auto* coefficients = std::get_if<Coefficients>(&source.transform)) return coefficients->stage;
  // The physical object already folds activation, but the logical value must
  // retain it when its expression is used beyond that one consumer.
  if (const auto* activated = std::get_if<ActivatedCoefficients>(&source.transform)) return activated->stage;
  return std::nullopt;
}
}  // namespace forward_row_values
