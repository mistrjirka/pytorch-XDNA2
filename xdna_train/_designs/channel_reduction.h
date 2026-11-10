// Channel reduction of an immutable window tile. Keep sixteen pixel lanes
// in FP32 and round once to BF16 after the final channel, not after each term.
#pragma once
#include "unary_math.h"
#include "channel_reduction_bits.h"
#include "unary_tile_geometry.h"

namespace channel_reduction {
// One exported part contains eight rows. Other lanes are computation padding.
// Source channels may cross the tile's 64-channel boundary. Wide output half1
// is padding and is handled by the exporter, not by a second reduction.
__attribute__((noinline)) static void sum_pixels(const uint16_t* x, uint16_t* output,
    bool narrow, unsigned half, unsigned first_row, unsigned first_channel,
    unsigned channels, unary_tile::Pixels valid) {
  alignas(64) float left[16], right[16], result[16];
  uint32_t sums[16];
  int scales[16];
  bool finite[16];
  {
    const unsigned base = first_row;
    #pragma clang loop unroll(disable)
    for (unsigned lane = 0; lane < 16; ++lane) sums[lane] = 0;
    #pragma clang loop unroll(disable)
    for (unsigned channel = 0; channel < channels; ++channel) {
      #pragma clang loop unroll(disable)
      for (unsigned lane = 0; lane < 16; ++lane) {
        const unsigned row = base + lane;
        const uint32_t a = sums[lane];
        const uint32_t b = lane < 8 && valid.contains(row) ? uint32_t(x[unary_tile::offset(narrow ? half : (first_channel + channel) / 64, row, (first_channel + channel) % 64)]) << 16 : 0;
        const uint32_t am = a & 0x7fffffffU, bm = b & 0x7fffffffU;
        finite[lane] = am < 0x7f800000U && bm < 0x7f800000U;
        if (!finite[lane]) {
          sums[lane] = am > 0x7f800000U || bm > 0x7f800000U ||
              (am == 0x7f800000U && bm == 0x7f800000U && ((a ^ b) & 0x80000000U))
              ? 0x7fc00000U : am == 0x7f800000U ? a : b;
          left[lane] = right[lane] = 0;
          scales[lane] = 0;
        } else {
          const unsigned maximum = (am > bm ? am : bm) >> 23;
          // Recompute per ADDITION, not per row. A fixed row scale loses tiny
          // values after cancellation of large terms (the v1 counterexample).
          const int scale = maximum < 64 ? 32 : maximum > 240 ? -32 : 0;
          scales[lane] = scale;
          left[lane] = unary_math::from_bits(scale_float(a, scale));
          right[lane] = unary_math::from_bits(scale_float(b, scale));
        }
      }
      aie::store_v(result, aie::add(aie::load_v<16>(left), aie::load_v<16>(right)));
      #pragma clang loop unroll(disable)
      for (unsigned lane = 0; lane < 16; ++lane)
        if (finite[lane]) sums[lane] = scale_float(unary_math::bits(result[lane]), -scales[lane]);
    }
    #pragma clang loop unroll(disable)
    for (unsigned lane = 0; lane < 16; ++lane) {
      uint16_t bits = unary_bits::round(sums[lane]);
      if (!(bits & 0x7fffU)) bits = 0;
      output[lane] = lane < 8 && valid.contains(base + lane) ? bits : 0;
    }
  }
}
}  // namespace channel_reduction
