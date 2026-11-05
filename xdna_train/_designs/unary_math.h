// Unary bf16 arithmetic for chunk attachments. Callers own layouts, valid-lane
// masks and saved-value lifetimes. Instantiate only requested operation sets.
#pragma once
#include "unary_bits.h"
#include <aie_api/aie.hpp>

namespace unary_math {
enum class Forward { Tanh, Sigmoid };
enum class Backward { Tanh, Sigmoid };
using F = aie::vector<float, 16>;
using I = aie::vector<int32_t, 16>;
// Vector helpers stay inline. With both tanh and sigmoid in one program,
// Peano outlined the shared negative_exp and spilled every live vector (and
// its hoisted constants) across the call: tanh / sigmoid frames grew from
// 576 / 256 to 1280 / 1088 bytes. A deliberately outlined helper with only x
// live was worse (2304 / 1088). Inlining costs 704 code bytes when both
// operations are compiled; single-operation programs are unchanged.
__attribute__((always_inline)) static inline F constant(float x) { return aie::broadcast<float, 16>(x); }
__attribute__((always_inline)) static inline F multiply(F a, F b) { return aie::mul(a, b).to_vector<float>(); }
static inline float from_bits(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, 4);
  return value;
}
static inline uint32_t bits(float value) {
  uint32_t result;
  __builtin_memcpy(&result, &value, 4);
  return result;
}
__attribute__((always_inline)) static inline F reciprocal(F x) {
  F result = aie::inv(x);
  for (int i = 0; i < 2; ++i)
    result = multiply(result, aie::sub(constant(2.0f), multiply(x, result)));
  return result;
}
struct Exponential {
  F mantissa;
  I exponent;
};
// exp(-x) = mantissa*2^-exponent, with a degree-six polynomial on a
// half-ln(2) interval. SDK exp2/tanh exceeded the bf16 error bound.
__attribute__((always_inline)) static inline Exponential negative_exp(F x) {
  const I n =
      aie::to_fixed<int32_t>(multiply(x, constant(1.4426950408889634f)));
  const F r =
      aie::sub(multiply(aie::to_float(n), constant(0.6931471805599453f)), x);
  F p = constant(1.0f / 720.0f);
  p = aie::add(constant(1.0f / 120.0f), multiply(r, p));
  p = aie::add(constant(1.0f / 24.0f), multiply(r, p));
  p = aie::add(constant(1.0f / 6.0f), multiply(r, p));
  p = aie::add(constant(0.5f), multiply(r, p));
  p = aie::add(constant(1.0f), multiply(r, p));
  return {aie::add(constant(1.0f), multiply(r, p)), n};
}
__attribute__((always_inline)) static inline F bounded_exp(const Exponential &x) {
  const I n = aie::min(x.exponent, int32_t(24));
  const I exponent =
      aie::upshift(aie::sub(aie::broadcast<int32_t, 16>(127), n), 23);
  return multiply(x.mantissa, aie::vector_cast<float>(exponent));
}
// Each operation keeps its own out-of-line frame. Inlined into a caller's
// 512-value export loop, Peano spilled the polynomial vectors and grew that
// frame from 704 to 4416 bytes. One function holding both operations summed
// their frames (1664 bytes against 960 and 640), which overflowed core data
// beside a prologue conv's buffers.
static inline F magnitudes(const uint16_t *input, uint16_t maximum) {
  alignas(64) float absolute[16];
  for (int lane = 0; lane < 16; ++lane) {
    const uint16_t magnitude = input[lane] & 0x7fffU;
    absolute[lane] = from_bits(uint32_t(magnitude <= maximum ? magnitude : 0) << 16);
  }
  return aie::load_v<16>(absolute);
}
// The logistic core both forward operations share: for x = scale * |input|
// (zero above maximum), recips = 1 / (1 + e) and tails = mantissa(e) / (1 + e)
// with e = exp(-x) = mantissa * 2^-exponents. With both operations compiled it
// is out of line and carries only pointers across the call: tanh beside
// sigmoid with a prologue conv needed 17.6 KB of code when each inlined its
// own exp and reciprocal. Alone, an operation inlines it (1.3 KB smaller).
__attribute__((always_inline)) static inline void logistic_body(const uint16_t *input, uint16_t maximum, float scale,
                                                                float *recips, float *tails, int32_t *exponents) {
  const auto exp = negative_exp(multiply(magnitudes(input, maximum), constant(scale)));
  const F inv = reciprocal(aie::add(constant(1.0f), bounded_exp(exp)));
  aie::store_v(recips, inv);
  aie::store_v(tails, multiply(exp.mantissa, inv));
  aie::store_v(exponents, exp.exponent);
}
__attribute__((noinline)) static void logistic_shared(const uint16_t *input, uint16_t maximum, float scale,
                                                      float *recips, float *tails, int32_t *exponents) {
  logistic_body(input, maximum, scale, recips, tails, exponents);
}
template <bool Shared>
__attribute__((always_inline)) static inline void logistic(const uint16_t *input, uint16_t maximum, float scale,
                                                           float *recips, float *tails, int32_t *exponents) {
  if constexpr (Shared) logistic_shared(input, maximum, scale, recips, tails, exponents);
  else logistic_body(input, maximum, scale, recips, tails, exponents);
}
template <bool Shared>
__attribute__((noinline)) static void forward_tanh(const uint16_t *input, uint16_t *output) {
  alignas(64) float values[16], recips[16], tails[16];
  alignas(64) int32_t exponents[16];
  // (1 - e) / (1 + e) with e = exp(-2x): recips - tails * 2^-n, exact in
  // fp32 scaling because 2x <= 8 keeps n far below the bounded range.
  // The polynomial first: no vector is live across the logistic call.
  const F x = magnitudes(input, 0x4080U); // 4
  const F square = multiply(x, x);
  F p = constant(-1382.0f / 155925.0f);
  p = aie::add(constant(62.0f / 2835.0f), multiply(square, p));
  p = aie::add(constant(-17.0f / 315.0f), multiply(square, p));
  p = aie::add(constant(2.0f / 15.0f), multiply(square, p));
  p = aie::add(constant(-1.0f / 3.0f), multiply(square, p));
  aie::store_v(values, multiply(x, aie::add(constant(1.0f), multiply(square, p))));
  logistic<Shared>(input, 0x4080U, 2.0f, recips, tails, exponents);
  const I scale = aie::upshift(aie::sub(aie::broadcast<int32_t, 16>(127), aie::load_v<16>(exponents)), 23);
  aie::store_v(recips, aie::sub(aie::load_v<16>(recips), multiply(aie::load_v<16>(tails), aie::vector_cast<float>(scale))));
  for (int lane = 0; lane < 16; ++lane) {
    const uint16_t raw = input[lane], magnitude = raw & 0x7fffU,
                   sign = raw & 0x8000U;
    if (magnitude > 0x7f80U)
      output[lane] = 0x7fc0U;
    else if (magnitude <= 0x3b80U)
      output[lane] = raw;
    else if (magnitude >= 0x4080U)
      output[lane] = sign | 0x3f80U;
    else
      output[lane] =
          sign | unary_bits::round(bits(
                     magnitude <= 0x3f00U ? values[lane] : recips[lane]));
  }
}
template <bool Shared>
__attribute__((noinline)) static void forward_sigmoid(const uint16_t *input, uint16_t *output) {
  alignas(64) float values[16], tails[16];
  alignas(64) int32_t exponents[16];
  logistic<Shared>(input, 0x42b1U, 1.0f, values, tails, exponents); // 88.5
  for (int lane = 0; lane < 16; ++lane) {
    const uint16_t raw = input[lane], magnitude = raw & 0x7fffU;
    if (magnitude > 0x7f80U)
      output[lane] = 0x7fc0U;
    // Torch's fp32 exp overflows beyond this last finite bf16 argument.
    else if (magnitude > 0x42b1U)
      output[lane] = raw & 0x8000U ? 0 : 0x3f80U;
    else
      output[lane] = raw & 0x8000U ? unary_bits::round(bits(tails[lane]),
                                                       -exponents[lane])
                                   : unary_bits::round(bits(values[lane]));
  }
}
// The stage's validated operation must belong to Operations. A program that
// requests one operation references only that body.
template <unsigned Operations>
static inline void forward(Forward operation, const uint16_t *input, uint16_t *output) {
  static_assert(Operations > 0 && Operations < 4);
  if constexpr (Operations == 1) forward_tanh<false>(input, output);
  else if constexpr (Operations == 2) forward_sigmoid<false>(input, output);
  else if (operation == Forward::Tanh) forward_tanh<true>(input, output);
  else forward_sigmoid<true>(input, output);
}
// Out of line like the forward bodies: the export loop calls it per 16 values.
template <unsigned Operations>
__attribute__((noinline)) static void backward(Backward operation, const uint16_t *gradient,
                            const uint16_t *saved, uint16_t *output) {
  static_assert(Operations > 0 && Operations < 4);
  const int mode = Operations == 1               ? 3
                   : Operations == 2             ? 4
                   : operation == Backward::Tanh ? 3
                                                 : 4;
  alignas(64) float g[16], y[16], original_y[16], result[16];
  int scales[16];
  for (int lane = 0; lane < 16; ++lane) {
    const auto gn = unary_bits::normalized(gradient[lane]);
    const auto yn = unary_bits::normalized(saved[lane]);
    g[lane] = from_bits(gn.bits);
    y[lane] = from_bits(yn.bits);
    const uint32_t raw = uint32_t(saved[lane]) << 16;
    original_y[lane] =
        from_bits(yn.scale || (raw & 0x7fffffffU) >= 0x7f800000U ? 0 : raw);
    scales[lane] = -(gn.scale + (mode == 4 ? yn.scale : 0));
  }
  const F gv = aie::load_v<16>(g), original = aie::load_v<16>(original_y);
  const F value =
      mode == 3
          ? multiply(gv, aie::sub(constant(1.0f), multiply(original, original)))
          : multiply(multiply(gv, aie::load_v<16>(y)),
                     aie::sub(constant(1.0f), original));
  aie::store_v(result, value);
  for (int lane = 0; lane < 16; ++lane) {
    const uint16_t grad = gradient[lane], ym = saved[lane] & 0x7fffU,
                   gm = grad & 0x7fffU;
    const bool zero_derivative =
        mode == 3 ? ym == 0x3f80U : ym == 0 || saved[lane] == 0x3f80U;
    const bool negative =
        mode == 3 ? ym > 0x3f80U : bool(saved[lane] & 0x8000U) || ym > 0x3f80U;
    const uint16_t sign = (grad & 0x8000U) ^ (negative ? 0x8000U : 0);
    if (ym > 0x7f80U || gm > 0x7f80U)
      output[lane] = 0x7fc0U;
    else if (ym == 0x7f80U)
      output[lane] = gm == 0 ? 0x7fc0U : sign | 0x7f80U;
    else if (gm == 0x7f80U)
      output[lane] = zero_derivative ? 0x7fc0U : sign | 0x7f80U;
    else if (gm == 0 || zero_derivative)
      output[lane] = sign;
    else
      output[lane] = unary_bits::round(bits(result[lane]), scales[lane]);
  }
}
} // namespace unary_math
