#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <variant>

namespace conv_input_geometry {
using Shape = std::array<int64_t, 4>;
using Axes = std::array<int64_t, 2>;
struct StemShift { int64_t first, groups, channels; };
struct Im2col {};
struct Plan {
  std::variant<StemShift, Im2col> transform;
  Shape input, weight;
  Axes stride, padding;
};

inline int64_t channel_product(int64_t a, int64_t b) {
  if (a <= 0 || b <= 0 || a > std::numeric_limits<int64_t>::max() / b)
    throw std::overflow_error("transformed convolution channels overflow");
  return a * b;
}
inline int64_t floor_div(int64_t a, int64_t b) {
  const auto q = a / b;
  return q - (a % b < 0);
}
inline StemShift stem_shift(int64_t kernel, int64_t stride, int64_t padding, int64_t channels) {
  if (kernel <= 0 || stride <= 0 || padding < 0 || channels <= 0)
    throw std::invalid_argument("invalid stem transform geometry");
  const int64_t first = floor_div(-padding, stride);
  const int64_t last = floor_div(kernel - 1 - padding, stride);
  const int64_t groups = (last - first) / 3 + 1;
  const auto group_channels = channel_product(channel_product(groups, groups), channels);
  return {first, groups, channel_product(channel_product(group_channels, stride), stride)};
}
inline int64_t output_axis(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
  const auto max = std::numeric_limits<int64_t>::max();
  if (input <= 0 || kernel <= 0 || stride <= 0 || padding < 0 || padding > (max - input) / 2)
    throw std::invalid_argument("invalid convolution output geometry");
  const int64_t padded = input + 2 * padding;
  if (padded < kernel) throw std::invalid_argument("convolution kernel exceeds padded input");
  return (padded - kernel) / stride + 1;
}

// Transform selection and effective shapes must not run pending tensor writers.
inline Plan plan(const Shape& input, const Shape& weight, const Axes& stride, const Axes& padding, bool device_input) {
  for (const auto size : input) if (size <= 0) throw std::invalid_argument("empty convolution input geometry");
  for (const auto size : weight) if (size <= 0) throw std::invalid_argument("empty convolution weight geometry");
  if (input[1] != weight[1] || weight[2] != weight[3])
    throw std::invalid_argument("input transform requires matching channels and a square kernel");
  const int64_t height = output_axis(input[2], weight[2], stride[0], padding[0]);
  const int64_t width = output_axis(input[3], weight[3], stride[1], padding[1]);
  if (device_input && stride[0] == stride[1] && padding[0] == padding[1]) {
    const auto shift = stem_shift(weight[2], stride[0], padding[0], input[1]);
    if (shift.channels <= 64)
      return {shift, {input[0], 64, height, width}, {weight[0], 64, 3, 3}, stride, padding};
  }
  const auto channels = channel_product(channel_product(input[1], weight[2]), weight[3]);
  return {Im2col{}, {input[0], channels, height, width}, {weight[0], channels, 1, 1}, stride, padding};
}
}  // namespace conv_input_geometry
