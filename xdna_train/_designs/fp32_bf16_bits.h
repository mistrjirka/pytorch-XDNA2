#pragma once
#include <cstdint>

namespace fp32_bf16_bits {
// C10's CPU BFloat16 conversion, expressed entirely in unsigned integer bits.
// Canonicalize every NaN (including negative/signaling NaNs); preserve signed
// zeros and gradual underflow without depending on native floating-point FTZ.
inline uint16_t narrow(uint32_t bits) {
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
} // namespace fp32_bf16_bits
