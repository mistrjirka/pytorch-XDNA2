#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace halfword_leaky_vector {
using V = aie::vector<uint32_t, 16>;
using Mask = aie::mask<16>;
inline V c(uint32_t n) { return aie::broadcast<uint32_t, 16>(n); }
inline V band(V v, uint32_t m) { return aie::bit_and(m, v); }
inline V hi(V v, unsigned n) { return aie::accum<acc64, 16>(v).to_vector<uint32_t>(n); }
inline V lo(V v, unsigned n) { return aie::upshift(v, n); }
inline V choose(Mask m, V yes, V no) { return aie::select(no, yes, m); }
inline V bit(Mask m) { return choose(m, c(1), c(0)); }
inline Mask slt(V v, int32_t n) { return aie::lt(aie::vector_cast<int32_t>(v), n); }

struct Slope {
  uint32_t magnitude, sign, mantissa;
  int32_t exp;
};
inline Slope decode(uint32_t contents) {
  const uint32_t magnitude = contents & 0x7fffffff;
  const uint32_t mantissa = magnitude & 0x7fffff;
  const int32_t e = int32_t(magnitude >> 23);
  const int32_t shift = !e && mantissa ? int32_t(__builtin_clz(mantissa)) - 8 : 0;
  return {magnitude, (contents >> 16) & 0x8000, shift ? mantissa << shift : mantissa | 0x800000,
          shift ? 1 - shift : e};
}

inline V round_shift(V product, unsigned shift) {
  const auto q = hi(product, shift);
  const auto remainder = band(product, (1u << shift) - 1);
  const auto midpoint = c(1u << (shift - 1));
  return aie::add(q, bit(aie::gt(remainder, midpoint) | (aie::eq(remainder, midpoint) & aie::eq(band(q, 1), 1u))));
}

// Variable right shift-with-RNE for the binary32 subnormal result. A power
// of two per lane turns that shift into an exact unsigned integer product.
inline V subnormal(V product, V shift) {
  const auto s = aie::min(aie::max(shift, c(1)), c(31));
  const auto powers = aie::accum<acc64, 16>(lo(aie::sub(c(158), s), 7)).to_vector<uint16_t>(0);
  const auto factors = aie::to_fixed_floor<int32_t>(aie::vector_cast<bfloat16>(powers)).cast_to<uint32_t>();
  const auto scaled = aie::mul(product, factors);
  const auto q = scaled.template to_vector<uint32_t>(31);
  const auto r = band(scaled.template to_vector<uint32_t>(0), 0x7fffffff);
  const auto round = aie::gt(r, 0x40000000u) | (aie::eq(r, 0x40000000u) & aie::eq(band(q, 1), 1u));
  return choose(aie::lt(shift, 32u), aie::add(q, bit(round)),
                bit(aie::eq(shift, 32u) & aie::gt(product, 0x80000000u)));
}

// x is one zero-extended BF16 word per lane. Preserve the FP32 rounding
// boundary (including gradual underflow) before the final BF16 RNE.
inline V leaky(V x, const Slope& slope) {
  const auto m = band(x, 0x7fff);
  const auto exponent = hi(m, 7);
  const auto denormal = aie::eq(exponent, 0u);
  auto mantissa = aie::add(band(m, 127), choose(denormal, c(0), c(128)));
  auto e = choose(denormal, c(1), exponent);
  for (unsigned step = 4; step; step /= 2) {
    const auto missing = aie::lt(mantissa, 128u >> (step - 1));
    mantissa = choose(missing, lo(mantissa, step), mantissa);
    e = choose(missing, aie::sub(e, c(step)), e);
  }
  const auto product = aie::mul(mantissa, c(slope.mantissa)).template to_vector<uint32_t>(0);
  const auto top = hi(product, 31);
  e = aie::add(e, aie::add(c(uint32_t(slope.exp - 127)), top));
  const auto high = aie::eq(top, 1u);
  const auto q = choose(high, round_shift(product, 8), round_shift(product, 7));
  auto bits = aie::add(lo(aie::sub(e, c(1)), 23), q);
  bits = choose(slt(e, 1), subnormal(product, aie::sub(aie::add(c(8), top), e)), bits);
  bits = choose(~slt(e, 255), c(0x7f800000), bits);
  const auto empty = aie::eq(m, 0u);
  const auto infinite = aie::eq(m, 0x7f80u);
  auto unordered = aie::gt(m, 0x7f80u);
  if (slope.magnitude == 0) {
    bits = c(0);
    unordered |= infinite;
  } else if (slope.magnitude >= 0x7f800000) {
    bits = c(0x7f800000);
    unordered |= empty;
    if (slope.magnitude != 0x7f800000) unordered = aie::eq(c(0), c(0));
  } else {
    bits = choose(empty, c(0), choose(infinite, c(0x7f800000), bits));
  }
  const auto narrow = hi(aie::add(bits, aie::add(c(0x7fff), band(hi(bits, 16), 1))), 16);
  const auto sign = aie::bit_xor(slope.sign, band(x, 0x8000));
  return choose(aie::gt(x, 0u) & aie::le(x, 0x7f80u), x,
                choose(unordered, c(0x7fc0), aie::add(narrow, sign)));
}
} // namespace halfword_leaky_vector
