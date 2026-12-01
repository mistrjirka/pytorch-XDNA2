#pragma once

#include "halfword_leaky_vector.h"

namespace sigmoid_backward_vector {
using namespace halfword_leaky_vector;  // unsigned vector shifts, masks, and RNE
using F = aie::vector<float, 16>;

struct Normalized {
  V bits;
  Mask scaled;
};

// Same exponent adjustment as unary_bits::normalized. Only subnormal
// magnitudes need a leading-bit search; masks keep it lane-parallel.
inline Normalized normalize(V raw, V magnitude) {
  const auto exceptional = aie::eq(magnitude, 0u) | aie::ge(magnitude, 0x7f80u);
  const auto scaled = aie::lt(magnitude, 0x2000u) & ~exceptional;
  auto bits = lo(aie::add(raw, choose(scaled, c(0x1000), c(0))), 16);
  const auto denormal = aie::lt(magnitude, 128u) & scaled;
  if (!denormal.empty()) {
    auto mantissa = magnitude;
    auto exponent = c(33);
    for (unsigned step = 4; step; step /= 2) {
      const auto shift = aie::lt(mantissa, 128u >> (step - 1));
      mantissa = choose(shift, lo(mantissa, step), mantissa);
      exponent = choose(shift, aie::sub(exponent, c(step)), exponent);
    }
    const auto sig = aie::bit_or(lo(band(raw, 0x8000), 16), lo(band(mantissa, 127), 16));
    bits = choose(denormal, aie::bit_or(sig, lo(exponent, 23)), bits);
  }
  return {choose(exceptional, c(0), bits), scaled};
}

// Direct round of scaled FP32 bits (not an FP32 scale followed by BF16
// conversion). The latter would flush or double-round at the BF16 boundary.
inline V round_scaled(V bits, V scale) {
  const auto absolute = band(bits, 0x7fffffff);
  const auto exponent = hi(absolute, 23);
  const auto denormal = aie::eq(exponent, 0u);
  const auto e = aie::sub(choose(denormal, c(1), exponent), scale);
  const auto tiny = slt(e, 1);
  auto rounded = hi(aie::add(absolute, aie::add(c(0x7fff), band(hi(absolute, 16), 1))), 16);
  rounded = aie::sub(rounded, lo(scale, 7));
  if (!(tiny | denormal).empty()) {
    // Without an implicit leading one an FP32 subnormal is already a
    // BF16-subnormal significand; no leading-zero normalization is needed.
    const auto mantissa = aie::add(band(absolute, 0x7fffff), choose(denormal, c(0), c(0x800000)));
    rounded = choose(tiny | denormal, subnormal(mantissa, aie::sub(c(17), e)), rounded);
  }
  rounded = choose(aie::eq(exponent, 255u),
                   choose(aie::eq(band(absolute, 0x7fffff), 0u), c(0x7f80), c(0x7fc0)), rounded);
  return aie::bit_or(rounded, band(hi(bits, 16), 0x8000));
}

inline void apply(const uint16_t *gradient, const uint16_t *saved, uint16_t *output) {
  const auto grad = aie::unpack(aie::load_v<16>(gradient));
  const auto y = aie::unpack(aie::load_v<16>(saved));
  const auto gm = band(grad, 0x7fff), ym = band(y, 0x7fff);
  const auto before = aie::swap_rounding(aie::rounding_mode::floor);
  const auto g = normalize(grad, gm), s = normalize(y, ym);
  const auto original = choose(s.scaled, c(0), s.bits);
  aie::set_rounding(before);
  const F product = aie::mul(g.bits.cast_to<float>(), s.bits.cast_to<float>()).to_vector<float>();
  const F delta = aie::sub(aie::broadcast<float, 16>(1.0f), original.cast_to<float>());
  const F result = aie::mul(product, delta).to_vector<float>();
  aie::set_rounding(aie::rounding_mode::floor);
  const auto g_zero = aie::eq(gm, 0u), g_inf = aie::eq(gm, 0x7f80u);
  const auto y_inf = aie::eq(ym, 0x7f80u);
  const auto zero_delta = aie::eq(ym, 0u) | aie::eq(y, 0x3f80u);
  const auto negative = aie::gt(ym, 0x3f80u) | ~aie::eq(band(y, 0x8000), 0u);
  const auto sign = aie::bit_xor(band(grad, 0x8000), choose(negative, c(0x8000), c(0)));
  const auto nan = aie::gt(gm, 0x7f80u) | aie::gt(ym, 0x7f80u) | (y_inf & g_zero) |
                   (g_inf & zero_delta);
  const auto scale = aie::add(choose(g.scaled, c(32), c(0)), choose(s.scaled, c(32), c(0)));
  auto bits = round_scaled(result.cast_to<uint32_t>(), scale);
  bits = choose(g_zero | zero_delta, sign, bits);
  bits = choose(y_inf | g_inf, aie::bit_or(sign, c(0x7f80)), bits);
  bits = choose(nan, c(0x7fc0), bits);
  aie::store_v(output, aie::accum<acc64, 16>(bits).to_vector<uint16_t>(0));
  aie::set_rounding(before);
}
} // namespace sigmoid_backward_vector
