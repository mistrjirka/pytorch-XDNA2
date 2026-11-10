#pragma once
#include "unary_bits.h"

namespace channel_reduction {
// Power-of-two scaling is integer-only so hardware never receives a subnormal.
// The inverse also preserves FP32 overflow and subnormal rounding.
inline uint32_t scale_float(uint32_t bits, int scale) {
  const uint32_t sign = bits & 0x80000000U;
  const unsigned exponent = (bits >> 23) & 255U;
  uint32_t mantissa = bits & 0x7fffffU;
  if (exponent == 255 || !(bits & 0x7fffffffU)) return bits;
  int adjusted = int(exponent ? exponent : 1) + scale;
  if (exponent) mantissa |= 0x800000U;
  while (!(mantissa & 0x800000U)) { mantissa <<= 1; --adjusted; }
  if (adjusted >= 255) return sign | 0x7f800000U;
  if (adjusted <= 0) {
    const int shift = 1 - adjusted;
    return sign | (shift > 24 ? 0 : unary_bits::round_shift(mantissa, shift));
  }
  return sign | (uint32_t(adjusted) << 23) | (mantissa & 0x7fffffU);
}

}  // namespace channel_reduction
