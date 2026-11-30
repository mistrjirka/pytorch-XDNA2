#pragma once
#include "float_loss_bits.h"

// Isolated tracked-BN scalar update. Inputs and outputs are BF16 encodings;
// batch variance is the already-rounded biased variance, not a reduction.
namespace bn_running_blend_bits {
using namespace float_loss_bits;
constexpr uint32_t max_count = 1u << 20;

// Precondition: count <= max_count. Counts 0 and 1 follow the host fallback.
// For BF16 input, multiplication by count is exact in binary64 (at most 28
// significant bits). With this bound, a non-tie rational quotient is farther
// than half a binary64 ULP from an FP32 midpoint, so the host's binary64
// division followed by FP32 rounding agrees with exact rational RNE. Exact
// midpoints are representable in binary64. The restoring quotient retains
// guard/round/sticky bits, including for gradual FP32 underflow.
inline uint32_t unbiased(uint16_t variance, uint32_t count) {
  const uint32_t v = uint32_t(variance) << 16;
  const uint32_t magnitude = v & 0x7fffffffu, sign = v & 0x80000000u;
  if (magnitude > inf) return float_loss_bits::nan;
  if (count <= 1 || !magnitude || magnitude == inf) return v;
  int exponent;
  const uint32_t mantissa = detail::normalize(magnitude, exponent);
  uint64_t numerator = uint64_t(mantissa) * count;
  const uint64_t denominator = uint64_t(count - 1) << 23;
  if (numerator >= (denominator << 1)) { ++exponent; numerator >>= 1; }
  // Only count == 2 can reach the preceding branch, and then the numerator
  // is even, so the shift does not discard information.
  uint64_t rem = numerator - denominator;
  uint32_t quotient = 1;
  for (unsigned i = 0; i < 26; ++i) {
    rem <<= 1; quotient <<= 1;
    if (rem >= denominator) { rem -= denominator; ++quotient; }
  }
  return detail::pack(quotient | uint32_t(rem != 0), exponent - 26, sign);
}

struct result { uint16_t mean, variance; };
// Returns false without modifying out when count is outside the proven bound.
inline bool blend(uint16_t mean, uint16_t variance, uint16_t running_mean,
                  uint16_t running_variance, uint32_t count, uint16_t momentum,
                  result& out) {
  if (count > max_count) return false;
  const uint32_t mom = uint32_t(momentum) << 16;
  const uint32_t keep = uint32_t(narrow(sub(one, mom))) << 16;
  const auto update = [mom, keep](uint32_t batch, uint16_t running) -> uint16_t {
    const uint32_t a = uint32_t(narrow(multiply(mom, batch))) << 16;
    const uint32_t b = uint32_t(narrow(multiply(keep, uint32_t(running) << 16))) << 16;
    return narrow(add(a, b));
  };
  out = {update(uint32_t(mean) << 16, running_mean),
         update(unbiased(variance, count), running_variance)};
  return true;
}
} // namespace bn_running_blend_bits
