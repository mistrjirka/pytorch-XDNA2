#pragma once

// x / c for bf16 x as CPU PyTorch computes it, round_bf16(fl32(x / c)), as a
// product the prologue's divide mode evaluates exactly (conv3x3w_kernel.cc
// divide): an fp32 r with bf16(fl32(x * r)) equal to that quotient for every
// finite bf16 x, split into three bf16 pieces whose sum is r. x * p1 + x * p2
// fits the fp32 accumulator exactly and + x * p3 rounds once, so the core
// computes fl32(x * r).
//
// fl32(1 / c) is not always such an r (x * fl32(1 / c) rounds differently
// from x / c for some x), so the search tries the fp32 values within 4 ulp of
// it; every one of 307 measured divisors had one. No r: nullopt, and the stage
// runs on the host (also for c = 0, infinite or NaN, whose quotients the
// divide mode does not model).
//
// The check models IEEE arithmetic. The NPU flushes subnormal inputs and
// partial products to zero, so quotients below about 2^-110 differ from torch
// on the hardware whatever r is (a property of all NPU arithmetic).

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>

namespace exact_division {

inline uint32_t float_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}
inline float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}
// c10::BFloat16's rounding: nearest, ties to even, NaN as 0x7FC0.
inline uint16_t bf16_bits(float f) {
  if (std::isnan(f)) return 0x7FC0;
  const uint32_t u = float_bits(f);
  return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}
// A bf16 piece the hardware keeps: zero or a normal number.
inline bool kept(uint32_t bits) { return (bits & 0x7FFFFFFFu) == 0 || (bits & 0x7F800000u) != 0; }

// Pieces of r: p1 its top 16 bits, p2 the top 16 bits of the rest, p3 the
// exact remainder (nullopt when it needs more than 8 significant bits or a
// piece is subnormal).
inline std::optional<std::array<uint16_t, 3>> pieces(float r) {
  const uint32_t p1 = float_bits(r) & 0xFFFF0000u;
  const float rest = r - from_bits(p1);  // exact: the low 16 bits of r
  const uint32_t p2 = float_bits(rest) & 0xFFFF0000u;
  const uint32_t p3 = float_bits(rest - from_bits(p2));  // exact as well
  if ((p3 & 0xFFFFu) != 0 || !kept(p1) || !kept(p2) || !kept(p3)) return std::nullopt;
  return std::array<uint16_t, 3>{uint16_t(p1 >> 16), uint16_t(p2 >> 16), uint16_t(p3 >> 16)};
}

// Whether bf16(fl32(x * r)) is bf16(fl32(x / c)) for every finite nonzero
// bf16 x (zero and infinite x take the divide mode's sign path).
inline bool matches(float c, float r) {
  for (uint32_t b = 0; b < 0x10000u; ++b) {
    const float x = from_bits(b << 16);
    if (!std::isfinite(x) || x == 0.f) continue;
    const uint16_t want = bf16_bits(x / c);
    // The double product of two floats is exact; one rounding to fp32.
    const uint16_t got = bf16_bits(static_cast<float>(static_cast<double>(x) * static_cast<double>(r)));
    if (want != got) return false;
  }
  return true;
}

inline std::optional<std::array<uint16_t, 3>> reciprocal(float c) {
  if (!std::isfinite(c) || c == 0.f) return std::nullopt;
  const uint32_t r0 = float_bits(1.f / c);
  for (int32_t d : {0, 1, -1, 2, -2, 3, -3, 4, -4}) {
    const float r = from_bits(r0 + static_cast<uint32_t>(d));
    if (!std::isnormal(r) || std::signbit(r) != std::signbit(c)) continue;
    const auto split = pieces(r);
    if (split && matches(c, r)) return split;
  }
  return std::nullopt;
}

}  // namespace exact_division
