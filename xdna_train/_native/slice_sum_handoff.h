#pragma once

#include "dw_stream.h"
#include <cstddef>
#include <cstdint>

namespace slice_sum_handoff {
inline constexpr int64_t pitch = 128;
inline bool admit(int64_t c, bool first_copy, bool second_copy, bool exact_dw_reader) {
  return c > 0 && c <= 64 && first_copy && second_copy && exact_dw_reader;
}
inline bool input(int64_t stride, size_t blocks, bool zero_channels, bool pending) {
  return stride == pitch && blocks == 1 && zero_channels && !pending;
}
inline bool publication(int64_t groups, int64_t wp, int64_t rows, int64_t stride,
                        size_t capacity, bool zero_padding, bool zero_channels) {
  return groups > 0 && wp > 0 && rows > 0 && stride == pitch && zero_padding && zero_channels &&
      capacity / (pitch * sizeof(uint16_t)) >= size_t(groups * dw_stream::kGroupOutRows + dw_stream::direct_tail(wp));
}
} // namespace slice_sum_handoff
