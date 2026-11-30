#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include "pixel_columns.h"

namespace dw_output_layout {
// The existing dW output ABI, in FP32 elements. A column owns one kernel
// row for one 64-channel input chunk, a core row owns 32 output channels.
inline constexpr int64_t columns = 6;
inline constexpr int64_t rows = 4;
inline constexpr int64_t core_values = 3 * 64 * 32;
inline constexpr int64_t pass_values = columns * rows * core_values;

struct Column {
  int64_t input_first;
  int64_t kernel_row;
};

class Pass {
 public:
  Pass(int64_t input_channels, int64_t output_channels, int64_t output_first,
       std::array<Column, columns> sources)
      : input_(input_channels), output_(output_channels), first_(output_first), sources_(sources) {
    if (input_ <= 0 || output_ <= 0 || first_ < 0 || first_ >= output_ || first_ % (rows * 32) ||
        input_ > std::numeric_limits<int64_t>::max() / 9 / output_)
      throw std::invalid_argument("invalid dW output dimensions");
    bool active = false;
    for (std::size_t i = 0; i < sources_.size(); ++i) {
      const auto& source = sources_[i];
      if (source.input_first < 0 || source.input_first % 64 || source.kernel_row < 0 || source.kernel_row >= 3)
        throw std::invalid_argument("invalid dW output column");
      if (source.input_first >= input_) continue;
      active = true;
      for (std::size_t j = 0; j < i; ++j)
        if (sources_[j].input_first == source.input_first && sources_[j].kernel_row == source.kernel_row)
          throw std::invalid_argument("duplicate dW output column");
    }
    if (!active) throw std::invalid_argument("dW output pass has no logical values");
  }

  int64_t input_channels() const { return input_; }
  int64_t output_channels() const { return output_; }
  int64_t output_first() const { return first_; }
  const std::array<Column,columns>& sources() const { return sources_; }
  int64_t output_values() const { return input_ * output_ * 9; }

  // Invert the same physical traversal without materializing a tensor-sized map.
  std::optional<int64_t> source_index(int64_t logical) const {
    if(logical<0 || logical>=output_values()) throw std::out_of_range("raw dW index exceeds its producer");
    const int64_t tap=logical%9,ci=logical/9%input_,co=logical/9/input_;
    if(co<first_ || co-first_>=rows*32) return std::nullopt;
    for(size_t col=0;col<sources_.size();++col) {
      const auto& source=sources_[col];
      if(source.kernel_row!=tap/3 || ci<source.input_first || ci-source.input_first>=64) continue;
      const auto c=ci-source.input_first,o=co-first_;
      return (int64_t(col)*rows+o/32)*core_values+
          ((((tap%3)*8+c/8)*4+(o%32)/8)*8+c%8)*8+o%8;
    }
    return std::nullopt;
  }

  // Describe only logical values, in the original producer traversal order.
  // The callback owns conversion or transfer. No tensor, buffer or job exists
  // here, and padding never becomes an optimizer value by shape inference.
  template <class F>
  void for_each_value(F&& f) const {
    for (int64_t col = 0; col < columns; ++col) {
      const auto& source = sources_[std::size_t(col)];
      if (source.input_first >= input_) continue;
      for (int64_t row = 0; row < rows; ++row) {
        if (row * 32 >= output_ - first_) continue;
        const int64_t output_base = first_ + row * 32;
        for (int64_t dx = 0; dx < 3; ++dx)
          for (int64_t cib = 0; cib < 8; ++cib)
            for (int64_t cob = 0; cob < 4; ++cob)
              for (int64_t a = 0; a < 8; ++a) {
                if (cib * 8 + a >= input_ - source.input_first) continue;
                const int64_t ci = source.input_first + cib * 8 + a;
                const int64_t begin = (col * rows + row) * core_values + (((dx * 8 + cib) * 4 + cob) * 8 + a) * 8;
                for (int64_t e = 0; e < 8; ++e) {
                  if (cob * 8 + e >= output_ - output_base) continue;
                  const int64_t co = output_base + cob * 8 + e;
                  const int64_t destination = ((co * input_ + ci) * 3 + source.kernel_row) * 3 + dx;
                  f(begin + e, destination);
                }
              }
      }
    }
  }

  template <class F>
  void for_each_pixel_value(const pixel_columns::Layout& columns, F&& f) const {
    if (columns.physical_columns() != input_)
      throw std::invalid_argument("pixel gradient differs from its raw producer");
    for_each_value([&](int64_t source, int64_t destination) {
      if (destination % 9 != 4) return;
      const int64_t matrix_column = destination / 9;
      if (const auto original = columns.original_column(matrix_column % input_))
        f(source, matrix_column / input_ * columns.logical_columns() + *original);
    });
  }

 private:
  int64_t input_, output_, first_;
  std::array<Column, columns> sources_;
};
}  // namespace dw_output_layout
