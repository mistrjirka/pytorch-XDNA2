#pragma once

#include "conv_input_geometry.h"
#include <optional>

namespace dw_operand_geometry {
using conv_input_geometry::Shape;
struct Center {};
struct Phase00 {};
struct Columns {};
struct Phases {};
struct TransposedPhases {};
struct StemRows {};
// A phase run's rows of a narrow tensor (a stride-2 conv's input, or a
// transposed conv's dY): phase 2a + b at channel (2a + b) P, P = the tensor's
// padded width (64 for 32 channels), the channels past C zero.  The dW reads
// all 4 P channels; its remap takes C per phase.
struct PaddedPhases { int64_t stride; };
using Transform = std::variant<Center, Phase00, Columns, Phases, TransposedPhases, StemRows, PaddedPhases>;
struct Plan {
  Transform transform;
  Shape input, gradient, weight;
};
struct Request {
  Shape input, gradient, weight;
  int64_t stride, padding;
  bool transposed;
};
inline bool same_request(const Request& a, const Request& b) {
  return a.input == b.input && a.gradient == b.gradient && a.weight == b.weight &&
         a.stride == b.stride && a.padding == b.padding && a.transposed == b.transposed;
}
inline const char* transform_name(const Transform& transform) {
  static const char* names[] = {"center", "phase00", "columns", "phases", "transposed_phases", "stem", "padded_phases"};
  static_assert(sizeof(names) / sizeof(*names) == std::variant_size<Transform>::value);
  return names[transform.index()];
}
struct Choices {
  Request request;
  Plan primary;
  // Availability belongs to the forward publisher, not a guessed future tag.
  std::optional<Plan> stem;
  // Phases of an input whose width is not whole 64-channel chunks, as the
  // phase run writes them (PaddedPhases); available only when it ran.
  std::optional<Plan> padded;
};
// The phase run's per-phase width (the executor's Grid::pad).
inline int64_t padded_width(int64_t c) { return c <= 64 ? 64 : c <= 128 ? 128 : (c + 127) / 128 * 128; }
inline bool valid_shape(const Shape& shape) {
  int64_t count = 1;
  for (int64_t size : shape) {
    if (size <= 0 || count > std::numeric_limits<int64_t>::max() / size) return false;
    count *= size;
  }
  return true;
}
// Free-standing dense dW consumes one sample/pixel row of each operand
// per reduction position. Folded Linear supplies its physical K here.
inline std::optional<int64_t> map_rows(const Request& r) {
  if (!valid_shape(r.input) || !valid_shape(r.gradient) || !valid_shape(r.weight) ||
      r.transposed || r.stride != 1 || r.padding != 0 || r.weight[2] != 1 || r.weight[3] != 1 ||
      r.weight[0] != r.gradient[1] || r.weight[1] != r.input[1] || r.input[0] != r.gradient[0] ||
      r.input[2] != r.gradient[2] || r.input[3] != r.gradient[3]) return std::nullopt;
  return r.input[0] * r.input[2] * r.input[3];
}
inline std::optional<Choices> plan(const Shape& input, const Shape& gradient, const Shape& weight,
                                   int64_t stride, int64_t padding, bool transposed) {
  if (!valid_shape(input) || !valid_shape(gradient) || !valid_shape(weight) || weight[2] != weight[3] ||
      input[0] != gradient[0] || stride <= 0 || padding < 0) return std::nullopt;
  const int64_t kernel = weight[2];
  if (input[1] != weight[transposed ? 0 : 1] || gradient[1] != weight[transposed ? 1 : 0]) return std::nullopt;
  Plan result{Center{}, input, gradient, {gradient[1], input[1], 3, 3}};
  if (!transposed) {
    try {
      if (gradient[2] != conv_input_geometry::output_axis(input[2], kernel, stride, padding) ||
          gradient[3] != conv_input_geometry::output_axis(input[3], kernel, stride, padding)) return std::nullopt;
    } catch (const std::invalid_argument&) { return std::nullopt; }
  }
  if (!transposed && kernel == 1 && padding == 0 && (stride == 1 || stride == 2)) {
    if (stride == 2) {
      result.transform = Phase00{};
      result.input[2] = (input[2] - 1) / 2 + 1;
      result.input[3] = (input[3] - 1) / 2 + 1;
    }
  } else if (kernel == 4 && stride == 2 && padding == 1) {
    const auto& source = transposed ? gradient : input;
    if (source[2] % 2 || source[3] % 2 || source[1] > std::numeric_limits<int64_t>::max() / 4) return std::nullopt;
    result.transform = transposed ? Transform{TransposedPhases{}} : Transform{Phases{}};
    result.input = {source[0], 4 * source[1], source[2] / 2, source[3] / 2};
    result.gradient = transposed ? input : gradient;
    if (result.input[2] != result.gradient[2] || result.input[3] != result.gradient[3]) return std::nullopt;
    result.weight = {result.gradient[1], result.input[1], 3, 3};
  } else if (!transposed && kernel != 3 && input[1] <= (512 / kernel) / kernel) {
    result.transform = Columns{};
    result.input = {input[0], input[1] * kernel * kernel, gradient[2], gradient[3]};
    result.weight = {gradient[1], result.input[1], 3, 3};
  } else return std::nullopt;
  if (!valid_shape(result.input) || !valid_shape(result.weight)) return std::nullopt;
  Choices choices{{input, gradient, weight, stride, padding, transposed}, result, std::nullopt};
  if (std::holds_alternative<Phases>(result.transform) || std::holds_alternative<TransposedPhases>(result.transform)) {
    const auto& source = transposed ? gradient : input;
    const int64_t width = padded_width(source[1]);
    if (width != source[1] && width <= std::numeric_limits<int64_t>::max() / 4) {
      Plan padded{PaddedPhases{width}, {source[0], 4 * width, result.input[2], result.input[3]}, result.gradient,
                  {result.gradient[1], 4 * width, 3, 3}};
      if (valid_shape(padded.input) && valid_shape(padded.weight)) choices.padded = padded;
    }
  }
  if (std::holds_alternative<Columns>(result.transform) && stride <= (64 / input[1]) / stride) {
    const auto shift = conv_input_geometry::stem_shift(kernel, stride, padding, input[1]);
    if (shift.channels <= 64) {
      Plan stem{StemRows{}, {input[0], 64, gradient[2], gradient[3]}, gradient, {gradient[1], 64, 3, 3}};
      if (valid_shape(stem.input) && valid_shape(stem.weight)) choices.stem = stem;
    }
  }
  return choices;
}
}  // namespace dw_operand_geometry
