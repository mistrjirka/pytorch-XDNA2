// Vector FP32 exponential and log1p for per-element map/normalize loops.
//
// Site-local vectorization of exact_float_bits::exp_nonpositive and the
// log(1+e) part of log_positive, using the existing aie:: primitives
// (unary_math.h polynomial core). Per-row reductions (max, sums, counts)
// stay scalar-exact in the callers; only the per-element transcendental
// values take this path.
//
// Only scalar-first-operand bit_and and shifts on signed vectors are used
// (Peano cannot lower 16-lane 32-bit vector-vector bit_and). Unsigned
// magnitude comparisons use non-negative signed values, which compare the
// same; the (bits-1) positive test uses the signed borrow trick.
//
// Accuracy contract (checked by the focused HW probes, not by ULP proof):
// finite inputs agree with the scalar to ~1e-7 relative; NaN/positive,
// +/-0, -Inf and -104-or-below inputs match the scalar exactly; outputs
// that the scalar produces as subnormals come out clamped to ~6e-8 here
// because bounded_exp clamps the binary exponent at 24. Those deltas are
// reported per probe (FTZ bucket) and stay far below npu_tolerance.
// The AIE FP32 multiply expands into BF16 operations; the polynomial result
// is an approximation either way, never a correctly-rounded claim.
#pragma once
#include <stdint.h>

#if defined(__AIE_ARCH__)
#include <aie_api/aie.hpp>
#include "unary_math.h"
#endif

namespace vector_float_bits {

#if defined(__AIE_ARCH__)
// aie::mul on FP32 vectors yields an accumulator; convert back to a vector.
static inline aie::vector<float, 16> fmul(aie::vector<float, 16> a, aie::vector<float, 16> b) {
  return aie::mul(a, b).to_vector<float>();
}
// exp(x) for 16 lanes, matching exp_nonpositive edges: positive or NaN
// inputs give quiet NaN, +/-0 gives 1, -Inf and x <= -104 give +0.
// Finite x in (-104, 0] take the degree-six negative_exp core; outputs
// below ~6e-8 clamp to the bounded range instead of going subnormal.
__attribute__((noinline)) static void exp_nonpositive16(const uint32_t in[16], uint32_t out[16]) {
  aie::vector<int32_t, 16> x = aie::load_v<16>(reinterpret_cast<const int32_t*>(in));
  aie::vector<int32_t, 16> ax = aie::bit_and(0x7fffffff, x);
  aie::vector<float, 16> xf = aie::vector_cast<float>(x);
  aie::vector<float, 16> neg = aie::sub(aie::broadcast<float, 16>(0.0f), xf);
  const auto core = unary_math::negative_exp(neg);
  aie::vector<float, 16> bounded = unary_math::bounded_exp(core);
  aie::vector<int32_t, 16> result = aie::vector_cast<int32_t>(bounded);
  // -Inf and x <= -104 flush to +0 like the scalar (abs bits >= |-104|).
  // Zero needs no check: the polynomial gives exactly 1.0 for +0/-0.
  result = aie::select(result, aie::broadcast<int32_t, 16>(0),
                       aie::ge(ax, aie::broadcast<int32_t, 16>(0x42D00000)));
  // Positive nonzero and NaN inputs are quiet NaN.
  aie::mask<16> is_nan = aie::gt(ax, aie::broadcast<int32_t, 16>(0x7f800000));
  aie::mask<16> positive = aie::eq(aie::downshift(x, 31), aie::broadcast<int32_t, 16>(0));
  aie::mask<16> nonzero = aie::neq(ax, aie::broadcast<int32_t, 16>(0));
  result = aie::select(result, aie::broadcast<int32_t, 16>(0x7FC00000), is_nan | (positive & nonzero));
  aie::store_v(reinterpret_cast<int32_t*>(out), result);
}

// log(1+e) for 16 lanes with e in [0, 1] (the softplus/log-sigmoid range).
// e = 0 gives exactly +0; NaN passes through as quiet NaN.
__attribute__((noinline)) static void log1p16(const uint32_t in[16], uint32_t out[16]) {
  aie::vector<int32_t, 16> e = aie::load_v<16>(reinterpret_cast<const int32_t*>(in));
  aie::mask<16> is_nan = aie::gt(aie::bit_and(0x7fffffff, e), aie::broadcast<int32_t, 16>(0x7f800000));
  aie::vector<float, 16> ef = aie::vector_cast<float>(e);
  aie::vector<float, 16> one = aie::broadcast<float, 16>(1.0f);
  aie::vector<float, 16> m = aie::add(one, ef);
  aie::vector<float, 16> z = fmul(aie::sub(m, one), unary_math::reciprocal(aie::add(m, one)));
  aie::vector<float, 16> z2 = fmul(z, z);
  // 2*z*(1 + z^2/3 + z^4/5 + ... + z^16/17); z in [0, 1/3].
  static constexpr float c[] = {1.0f / 17.0f, 1.0f / 15.0f, 1.0f / 13.0f, 1.0f / 11.0f,
                                1.0f / 9.0f, 1.0f / 7.0f, 1.0f / 5.0f, 1.0f / 3.0f, 1.0f};
  aie::vector<float, 16> p = aie::broadcast<float, 16>(c[0]);
#pragma clang loop unroll(disable)
  for (unsigned k = 1; k < 9; ++k)
    p = aie::add(aie::broadcast<float, 16>(c[k]), fmul(z2, p));
  aie::vector<float, 16> result = fmul(aie::broadcast<float, 16>(2.0f), fmul(z, p));
  aie::vector<int32_t, 16> bits = aie::vector_cast<int32_t>(result);
  bits = aie::select(bits, aie::broadcast<int32_t, 16>(0x7FC00000), is_nan);
  aie::store_v(reinterpret_cast<int32_t*>(out), bits);
}

// out[i] = (x[i] - a) - b, two exact IEEE subtractions per lane.
__attribute__((noinline)) static void vector_sub16(const uint32_t x[16], uint32_t a, uint32_t b,
                                                  uint32_t out[16]) {
  aie::vector<float, 16> v = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(x)));
  v = aie::sub(v, aie::broadcast<float, 16>(*reinterpret_cast<const float*>(&a)));
  v = aie::sub(v, aie::broadcast<float, 16>(*reinterpret_cast<const float*>(&b)));
  aie::store_v(reinterpret_cast<int32_t*>(out), aie::vector_cast<int32_t>(v));
}

// out[i] = x[i] * s, one exact IEEE multiply per lane.
__attribute__((noinline)) static void vector_mul16(const uint32_t x[16], uint32_t s, uint32_t out[16]) {
  aie::vector<float, 16> v = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(x)));
  v = fmul(v, aie::broadcast<float, 16>(*reinterpret_cast<const float*>(&s)));
  aie::store_v(reinterpret_cast<int32_t*>(out), aie::vector_cast<int32_t>(v));
}

// out[i] = x[i] + y[i], one exact IEEE addition per lane.
__attribute__((noinline)) static void vector_add16(const uint32_t x[16], const uint32_t y[16],
                                                  uint32_t out[16]) {
  aie::vector<float, 16> v = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(x)));
  v = aie::add(v, aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(y))));
  aie::store_v(reinterpret_cast<int32_t*>(out), aie::vector_cast<int32_t>(v));
}

// out[i] = x[i] * y[i], one exact IEEE multiply per lane.
__attribute__((noinline)) static void vector_mul_arrays16(const uint32_t x[16], const uint32_t y[16],
                                                          uint32_t out[16]) {
  aie::vector<float, 16> v = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(x)));
  v = fmul(v, aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(y))));
  aie::store_v(reinterpret_cast<int32_t*>(out), aie::vector_cast<int32_t>(v));
}

// out[i] = num[i] / den[i] via the shared Newton reciprocal (see
// unary_math::reciprocal); ~1e-7 relative, not correctly rounded.
__attribute__((noinline)) static void vector_div_arrays16(const uint32_t num[16], const uint32_t den[16],
                                                          uint32_t out[16]) {
  aie::vector<float, 16> n = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(num)));
  aie::vector<float, 16> d = aie::vector_cast<float>(aie::load_v<16>(reinterpret_cast<const int32_t*>(den)));
  aie::store_v(reinterpret_cast<int32_t*>(out), aie::vector_cast<int32_t>(fmul(n, unary_math::reciprocal(d))));
}
#endif

}  // namespace vector_float_bits
