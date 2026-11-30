#pragma once

#include "dw_stream.h"
#include "window_stream.h"

namespace pixel_linear {
enum class Direction { Forward, Transpose };

// Original coefficients keep channel-major columns. Only their consumer
// matrix and the folded activation use padded pixel-major columns.
class Matrix {
 public:
  Matrix(dw_stream::Shape weight, pixel_columns::Layout columns, Direction direction)
      : weight_(weight), columns_(std::move(columns)), direction_(direction) {
    if (weight_[0] <= 0 || weight_[0] > dw_stream::kMaxChunks * dw_stream::kKStep ||
        weight_[1] != columns_.logical_columns() || weight_[2] != 1 || weight_[3] != 1 ||
        columns_.physical_columns() > dw_stream::kMaxDirectInputChunks * dw_stream::kKStep)
      throw std::invalid_argument("pixel Linear exceeds paired matrix/dW geometry");
  }
  const pixel_columns::Layout& columns() const { return columns_; }
  bool transpose() const { return direction_ == Direction::Transpose; }
  int64_t input_channels() const { return transpose() ? weight_[0] : columns_.physical_columns(); }
  int64_t output_channels() const { return transpose() ? columns_.physical_columns() : weight_[0]; }
  int64_t zero_chunks() const {
    return transpose() ? 0 : (window_inputs::padded_channels(input_channels()) - input_channels()) / 64;
  }
  dw_stream::Shape effective_weight() const {
    // The existing D packing has nine tap slots with the pointwise weights
    // at the center. Reuse that dense tap walk rather than relabel its ABI.
    const int64_t kernel = transpose() ? 3 : 1;
    return {output_channels(), input_channels(), kernel, kernel};
  }
  dw_stream::Shape output_shape(const dw_stream::Shape& input) const {
    if (input[0] <= 0 || input[1] != input_channels() || input[2] != 1 || input[3] != 1)
      throw std::invalid_argument("pixel Linear needs its declared compact rows");
    return {input[0], output_channels(), 1, 1};
  }
  window_stream::Convolution recipe(int64_t groups, int64_t wp, bool statistics = false, bool bias = false) const {
    if (transpose() && bias) throw std::invalid_argument("transposed pixel matrix has no bias");
    window_stream::Convolution result(groups, wp, window_inputs::padded_channels(input_channels()),
                                      output_channels() <= 64, bias, !transpose(), statistics);
    if (zero_chunks()) {
      // An odd number of 64-wide pixels is shorter than a canonical matrix
      // row. Supply real zero rows for its extra chunk, never overread a row.
      result.taps.sources = {window_stream::InputRows{0, input_channels() / 64, 1},
                             window_stream::FixedRows{zero_chunks(), 64, 1}};
      if (bias) result.taps.sources.push_back(window_stream::FixedRows{1,64,1});
    }
    return result;
  }
 private:
  dw_stream::Shape weight_;
  pixel_columns::Layout columns_;
  Direction direction_;
};
}  // namespace pixel_linear
