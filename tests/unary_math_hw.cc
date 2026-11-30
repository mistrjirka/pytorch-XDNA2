// Hardware fixture only. Production stages call the layout-free helpers.
#include "unary_math.h"
#ifndef UNARY_MASK
#define UNARY_MASK 63
#endif
static_assert(UNARY_MASK > 0 && UNARY_MASK < 128);
#if UNARY_MASK & 64
#include "log_sigmoid_backward.h"
#endif

extern "C" void unary_chunk(const bfloat16 *input, const bfloat16 *object,
                            bfloat16 *output) {
  const int32_t *header = reinterpret_cast<const int32_t *>(object);
  const uint16_t *x = reinterpret_cast<const uint16_t *>(input);
  const uint16_t *saved = reinterpret_cast<const uint16_t *>(object + 32);
  uint16_t *y = reinterpret_cast<uint16_t *>(output);
  const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int row = 0; row < 16; ++row)
    for (int block = 0; block < 4; ++block) {
      const int first = row * 64 + block * 16;
      if (row < header[1] && block * 16 < header[2]) {
        for (int lane = 0; lane < 16; ++lane)
          y[first + lane] = 0;
        if constexpr (UNARY_MASK & 3)
          if (header[0] < 2)
            unary_math::forward<UNARY_MASK & 3>(
                header[0] == 0 ? unary_math::Forward::Tanh
                               : unary_math::Forward::Sigmoid,
                x + first, y + first);
        if constexpr (UNARY_MASK & 4)
          if (header[0] == 2)
            for (int lane = 0; lane < 16; ++lane)
              y[first + lane] =
                  unary_bits::clamp(x[first + lane], header[3], header[4]);
        if constexpr (UNARY_MASK & 24)
          if (header[0] == 3 || header[0] == 4)
            unary_math::backward<(UNARY_MASK >> 3) & 3>(
                header[0] == 3 ? unary_math::Backward::Tanh
                               : unary_math::Backward::Sigmoid,
                x + first, saved + first, y + first);
#if UNARY_MASK & 64
        if (header[0] == 6) {
          alignas(64) uint16_t negative[16];
          for(int lane=0;lane<16;++lane)
            negative[lane]=unary_log_sigmoid::negative_input(saved[first+lane]);
          unary_log_sigmoid::backward(x+first,negative,saved+1024+first,y+first);
        }
#endif
        if constexpr (UNARY_MASK & 32)
          if (header[0] == 5)
            for (int lane = 0; lane < 16; ++lane)
              y[first + lane] = unary_bits::interval_gradient(
                  x[first + lane], saved[first + lane], header[3], header[4],
                  header[5], header[6]);
      }
      for (int lane = 0; lane < 16; ++lane)
        if (row >= header[1] || block * 16 + lane >= header[2])
          y[first + lane] = 0;
    }
  aie::set_rounding(rounding);
}
