#pragma once
#include <stdint.h>

namespace unary_bits {
inline bool nan(uint32_t bits) { return (bits & 0x7fffffffU) > 0x7f800000U; }
// torch.sgn of a bf16 value: +-1, and +0 for +-0 and NaN (torch's CPU kernel
// gives 0 there too). A subnormal is not flushed.
inline uint16_t sign(uint16_t bits) {
  const uint16_t magnitude = bits & 0x7fffU;
  if (magnitude == 0 || magnitude > 0x7f80U) return 0;
  return bits & 0x8000U ? 0xbf80U : 0x3f80U;
}
inline uint32_t ordered(uint32_t bits) {
  if ((bits & 0x7fffffffU) == 0)
    return 0x80000000U;
  return bits & 0x80000000U ? ~bits : bits ^ 0x80000000U;
}
inline uint32_t round_shift(uint32_t mantissa, int shift) {
  if (shift > 24)
    return 0;
  const uint32_t whole = mantissa >> shift;
  const uint32_t rest = mantissa - (whole << shift);
  const uint32_t half = 1U << (shift - 1);
  return whole + (rest > half || (rest == half && (whole & 1U)));
}
// Round a scaled fp32 result directly to bf16, including subnormals. This
// avoids the target's bf16 conversion flushing a representable tiny result.
inline uint16_t round(uint32_t bits, int scale = 0) {
  const uint16_t sign = (bits >> 16) & 0x8000U;
  const uint32_t exponent = (bits >> 23) & 255U;
  uint32_t mantissa = bits & 0x7fffffU;
  if (exponent == 255)
    return sign | 0x7f80U | (mantissa ? 0x40U : 0);
  if (exponent == 0 && mantissa == 0)
    return sign;
  int adjusted = (exponent ? int(exponent) : 1) + scale;
  if (exponent)
    mantissa |= 0x800000U;
  while ((mantissa & 0x800000U) == 0) {
    mantissa <<= 1;
    --adjusted;
  }
  if (adjusted >= 255)
    return sign | 0x7f80U;
  if (adjusted <= 0)
    return sign | round_shift(mantissa, 17 - adjusted);
  uint32_t rounded = round_shift(mantissa, 16);
  if (rounded == 256) {
    rounded >>= 1;
    ++adjusted;
  }
  if (adjusted >= 255)
    return sign | 0x7f80U;
  return sign | (uint32_t(adjusted) << 7) | (rounded - 128);
}
struct Normalized {
  uint32_t bits;
  int scale;
};
// Inputs smaller than 2^-63 are raised by 2^32 before device arithmetic.
// Only integer operations touch bf16 subnormals and non-finite values.
inline Normalized normalized(uint16_t value) {
  const uint32_t sign = uint32_t(value & 0x8000U) << 16;
  const uint32_t magnitude = value & 0x7fffU;
  const uint32_t exponent = magnitude >> 7;
  uint32_t mantissa = magnitude & 127U;
  if (exponent == 255 || magnitude == 0)
    return {0, 0};
  if (exponent >= 64)
    return {uint32_t(value) << 16, 0};
  if (exponent)
    return {sign | ((exponent + 32) << 23) | (mantissa << 16), 32};
  int adjusted = 33;
  while ((mantissa & 128U) == 0) {
    mantissa <<= 1;
    --adjusted;
  }
  return {sign | (uint32_t(adjusted) << 23) | ((mantissa - 128U) << 16), 32};
}
inline uint16_t clamp(uint16_t input, uint32_t lower, uint32_t upper) {
  uint32_t value = uint32_t(input) << 16;
  if (nan(value) || nan(lower) || nan(upper))
    return 0x7fc0U;
  if (ordered(value) < ordered(lower))
    value = lower;
  if (ordered(value) > ordered(upper))
    value = upper;
  return round(value);
}
// BF16 scalar comparisons first convert their bounds to the input dtype.
// Inclusivity is a numerical rule supplied by the lowering, not inferred from
// the bounds. This PyTorch build uses an open interval for clamp backward.
inline uint16_t interval_gradient(uint16_t gradient, uint16_t saved,
                                  uint32_t lower, uint32_t upper,
                                  int inclusive = 0, int present = 3) {
  const uint32_t value = uint32_t(saved) << 16;
  lower = uint32_t(round(lower)) << 16;
  upper = uint32_t(round(upper)) << 16;
  if (nan(value) || ((present & 1) && nan(lower)) ||
      ((present & 2) && nan(upper)))
    return 0;
  const uint32_t key = ordered(value), low = ordered(lower),
                 high = ordered(upper);
  const bool after = !(present & 1) || (inclusive & 1 ? key >= low : key > low);
  const bool before =
      !(present & 2) || (inclusive & 2 ? key <= high : key < high);
  return after && before ? gradient : 0;
}
} // namespace unary_bits
