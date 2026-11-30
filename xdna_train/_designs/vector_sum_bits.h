#pragma once
// 16-lane FP32 partial sums with one fixed lane fold. Element i of a range
// accumulates into lane i % 16 in increasing i; the lanes then fold in lane
// order starting from +0. The AIE build adds 16 lanes per vector op; the host
// build runs the same order in exact soft float, so it is the bit model for
// every normal input (AIE flushes subnormals).
#include <stdint.h>
#include "exact_float_bits.h"
#if defined(__AIE_ARCH__)
#include <aie_api/aie.hpp>
#endif

namespace vector_sum_bits {
constexpr unsigned lanes = 16;

inline uint32_t fold(const uint32_t* lane) {
  uint32_t sum = 0;
  for (unsigned k = 0; k < lanes; ++k) sum = exact_float_bits::add(sum, lane[k]);
  return sum;
}

#if defined(__AIE_ARCH__)
using vf = aie::vector<float, lanes>;
inline vf widen(const uint16_t* p) {
  aie::accum<accfloat, lanes> a;
  a.from_vector(aie::load_v<lanes>(reinterpret_cast<const bfloat16*>(p)));
  return a.template to_vector<float>();
}
inline vf mulf(vf a, vf b) { return aie::mul(a, b).template to_vector<float>(); }
inline vf bcast(uint32_t bits) { return aie::broadcast<float, lanes>(__builtin_bit_cast(float, bits)); }
#endif

// Sum of BF16 words v[lo, hi) (lo may be unaligned; v is 32-byte aligned).
inline uint32_t sum_bf16(const uint16_t* v, unsigned lo, unsigned hi) {
  alignas(64) uint32_t lane[lanes] = {};
  unsigned i = lo;
#if defined(__AIE_ARCH__)
  for (; i < hi && (i & (lanes - 1)); ++i) lane[i & (lanes - 1)] = exact_float_bits::add(lane[i & (lanes - 1)], uint32_t(v[i]) << 16);
  vf acc = aie::load_v<lanes>(reinterpret_cast<const float*>(lane));
  for (; i + lanes <= hi; i += lanes) acc = aie::add(acc, widen(v + i));
  aie::store_v(reinterpret_cast<float*>(lane), acc);
#endif
  for (; i < hi; ++i) lane[i & (lanes - 1)] = exact_float_bits::add(lane[i & (lanes - 1)], uint32_t(v[i]) << 16);
  return fold(lane);
}

// Sum of FP32 words v[0, n) (v is 64-byte aligned).
inline uint32_t sum_f32(const uint32_t* v, unsigned n) {
  alignas(64) uint32_t lane[lanes] = {};
  unsigned i = 0;
#if defined(__AIE_ARCH__)
  vf acc = aie::zeros<float, lanes>();
  for (; i + lanes <= n; i += lanes) acc = aie::add(acc, aie::load_v<lanes>(reinterpret_cast<const float*>(v + i)));
  aie::store_v(reinterpret_cast<float*>(lane), acc);
#endif
  for (; i < n; ++i) lane[i & (lanes - 1)] = exact_float_bits::add(lane[i & (lanes - 1)], v[i]);
  return fold(lane);
}
}  // namespace vector_sum_bits
