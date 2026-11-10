#pragma once
#include "unary_math.h"

namespace unary_log_sigmoid {
// log_sigmoid_forward returns both values and the BF16 exp(-abs(x)) buffer
// read by log_sigmoid_backward. They are separate logical tile exports.
enum class Output { Value, Buffer };

__attribute__((noinline)) static void forward(const uint16_t* input, uint16_t* output, Output role) {
  using namespace unary_math;
  alignas(64) float mantissas[16], tails[16], logarithms[16], values[16];
  alignas(64) int32_t exponents[16];
  // Share the exponential and refined reciprocal with tanh and sigmoid.
  // A second inlined copy overflowed the required three-operation head.
  logistic_shared(input, 0x42c0U, 1.0f, values, tails, exponents, 2.0f, mantissas);
  if (role == Output::Buffer) {
    #pragma clang loop unroll(disable)
    for (unsigned lane = 0; lane < 16; ++lane) {
      const uint16_t magnitude = input[lane] & 0x7fffU;
      output[lane] = magnitude > 0x7f80U ? 0x7fc0U : magnitude > 0x42c0U ? 0 :
          round_result(bits(mantissas[lane]), -exponents[lane]);
    }
    return;
  }
  // The helper's tails are mantissa(exp)/(2+exp). Scaling after that
  // product gives the same q without a second exponential or reciprocal.
  const F q = bounded_exp({aie::load_v<16>(tails), aie::load_v<16>(exponents)});
  const F square = multiply(q, q);
  static constexpr float coefficients[] = {1.0f / 11.0f, 1.0f / 9.0f, 1.0f / 7.0f,
                                            1.0f / 5.0f, 1.0f / 3.0f, 1.0f};
  const F p = polynomial(square, coefficients);
  const F logarithm = multiply(multiply(constant(2.0f), q), p);
  aie::store_v(logarithms, logarithm);
  aie::store_v(values, aie::add(magnitudes(input, 0x42c0U), logarithm));
  #pragma clang loop unroll(disable)
  for (unsigned lane = 0; lane < 16; ++lane) {
    const uint16_t raw = input[lane], magnitude = raw & 0x7fffU;
    if (magnitude > 0x7f80U) output[lane] = 0x7fc0U;
    else if (raw & 0x8000U)
      output[lane] = magnitude >= 0x4180U ? raw : 0x8000U | round_result(bits(values[lane]));
    else if (magnitude > 0x42c0U) output[lane] = 0x8000U;
    // Keep the positive tail's exponent outside floating-point arithmetic:
    // a normal scaled mantissa still represents a subnormal BF16 result.
    else if (magnitude >= 0x4180U)
      output[lane] = 0x8000U | round_result(bits(mantissas[lane]), -exponents[lane]);
    else output[lane] = 0x8000U | round_result(bits(logarithms[lane]));
  }
}
}  // namespace unary_log_sigmoid
