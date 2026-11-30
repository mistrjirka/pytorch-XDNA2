#pragma once
#include <cstdint>

namespace unary_log_sigmoid {
inline bool negative_input(uint16_t value) {
  const uint16_t magnitude=value&0x7fffU;
  return (value&0x8000U) && magnitude && magnitude<=0x7f80U;
}

inline uint32_t round_fraction(uint32_t value,unsigned shift) {
  if (!shift) return value;
  if (shift>24) return 0;
  const uint32_t whole=value>>shift,rest=value-(whole<<shift),half=1U<<(shift-1);
  return whole+(rest>half || (rest==half && (whole&1U)));
}

// The CPU backward uses the actual saved buffer, not a new exponential.
// Its FP32 quotient must round before 1-q: an approximate reciprocal can turn
// the exact zero slope of a large buffer into a nonzero gradient.
inline uint32_t saved_ratio(uint16_t buffer) {
  const uint16_t magnitude=buffer&0x7fffU;
  if (magnitude>=0x7f80U) return 0x7fc00000U;
  const int field=magnitude>>7;
  if (field<102) return uint32_t(buffer)<<16; // 1+b rounds to 1
  if (magnitude>=0x4b80U) {
    // -2^24+1 is representable below the binade boundary. Other BF16
    // operands this large lose the added one under round-to-nearest-even.
    return buffer==0xcb80U ? 0x3f800001U : 0x3f800000U;
  }
  const int exponent=field-127;
  const uint32_t numerator=(128U+(magnitude&127U))<<16;
  uint32_t denominator;
  int denominator_exponent;
  const bool negative=buffer&0x8000U;
  if (exponent<0) {
    if (negative) {
      denominator=(1U<<24)-round_fraction(numerator,unsigned(-exponent-1));
      denominator_exponent=-1;
      if (denominator==(1U<<24)) {denominator>>=1;++denominator_exponent;}
      while (denominator<(1U<<23)) {denominator<<=1;--denominator_exponent;}
    } else {
      denominator=(1U<<23)+round_fraction(numerator,unsigned(-exponent));
      denominator_exponent=0;
    }
  } else {
    const uint32_t one=1U<<(23-exponent);
    denominator=negative ? numerator-one : numerator+one;
    denominator_exponent=exponent;
    if (!denominator) return 0xff800000U; // b=-1, denominator=+0
    if (denominator>=(1U<<24)) {denominator=round_fraction(denominator,1);++denominator_exponent;}
    while (denominator<(1U<<23)) {denominator<<=1;--denominator_exponent;}
  }
  uint32_t remainder=numerator,quotient=1;
  int result_exponent=exponent-denominator_exponent;
  if (remainder<denominator) {remainder<<=1;--result_exponent;}
  remainder-=denominator;
  // Only 24-bit unsigned division is needed. Avoid a soft-float division
  // helper and preserve the last quotient bit before cancellation in 1-q.
  for (unsigned bit=0;bit<23;++bit) {
    remainder<<=1;quotient<<=1;
    if (remainder>=denominator) {remainder-=denominator;quotient|=1;}
  }
  const uint32_t twice=remainder<<1;
  quotient+=twice>denominator || (twice==denominator && (quotient&1U));
  if (quotient==(1U<<24)) {quotient>>=1;++result_exponent;}
  const uint32_t sign=negative && exponent<0 ? 0x80000000U : 0;
  return sign | (uint32_t(result_exponent+127)<<23) | (quotient&0x7fffffU);
}

// The device FP32 subtraction loses low bits when 1-q cancels. Keep this
// scalar subtraction in integer significands, with the same FP32 rounding.
inline uint32_t one_minus_ratio(uint32_t ratio) {
  const uint32_t magnitude=ratio&0x7fffffffU;
  const bool negative=ratio&0x80000000U;
  if (magnitude>0x7f800000U) return 0x7fc00000U;
  if (magnitude==0x7f800000U) return ratio^0x80000000U;
  if (magnitude<0x33000000U) return 0x3f800000U;
  if (magnitude>=0x4c000000U) return ratio^0x80000000U;
  if (magnitude>=0x4b800000U) {
    if (ratio==0x4b800000U) return 0xcb7fffffU;
    return negative ? magnitude+(magnitude&1U) : 0x80000000U|(magnitude-(magnitude&1U));
  }
  const int exponent=int(magnitude>>23)-127;
  const uint32_t numerator=(1U<<23)|(magnitude&0x7fffffU);
  uint32_t mantissa,sign=0;
  int result_exponent;
  if (negative) {
    mantissa=exponent<0 ? (1U<<23)+round_fraction(numerator,unsigned(-exponent))
                       : numerator+(1U<<(23-exponent));
    result_exponent=exponent<0 ? 0 : exponent;
  } else if (exponent<0) {
    mantissa=(1U<<24)-round_fraction(numerator,unsigned(-exponent-1));
    result_exponent=-1;
  } else {
    mantissa=numerator-(1U<<(23-exponent));
    result_exponent=exponent;
    sign=0x80000000U;
  }
  if (!mantissa) return 0;
  if (mantissa>=(1U<<24)) {mantissa=round_fraction(mantissa,1);++result_exponent;}
  while (mantissa<(1U<<23)) {mantissa<<=1;--result_exponent;}
  return sign | (uint32_t(result_exponent+127)<<23) | (mantissa&0x7fffffU);
}

inline constexpr unsigned negative_mask_words=2*64*64/32;
// Only the predicate survives the first saved-window lease. The caller owns a
// disjoint scratch range until the second saved window and all exports finish.
template<unsigned WindowRows>
inline void preserve_input_predicates(const uint16_t* saved,uint32_t* mask) {
  static_assert(WindowRows>=128 && WindowRows%2==0);
  for (unsigned half=0;half<2;++half)
    for (unsigned row=0;row<64;++row)
      for (unsigned word=0;word<2;++word) {
        uint32_t flags=0;
        for (unsigned lane=0;lane<32;++lane) {
          const unsigned channel=word*32+lane;
          const unsigned at=(channel/8)*WindowRows*8+(half*(WindowRows/2)+row)*8+channel%8;
          if (negative_input(saved[at])) flags|=1U<<lane;
        }
        mask[(half*64+row)*2+word]=flags;
      }
}
inline uint16_t input_predicate(const uint32_t* mask,unsigned half,unsigned row,unsigned channel) {
  return uint16_t((mask[(half*64+row)*2+channel/32]>>(channel%32))&1U);
}

struct ProductOperand {uint32_t bits;int exponent;};
// Keep both multiplicands near one. Scaling the rounded result with integer
// bits avoids device flush-to-zero and overflow in intermediate products.
inline ProductOperand product_operand(uint32_t value) {
  const uint32_t sign=value&0x80000000U,magnitude=value&0x7fffffffU;
  if (!magnitude || magnitude>=0x7f800000U) return {0,0};
  uint32_t mantissa=magnitude&0x7fffffU;
  int exponent=int(magnitude>>23)-127;
  if (magnitude>>23) mantissa|=1U<<23;
  else {
    exponent=-126;
    while (mantissa<(1U<<23)) {mantissa<<=1;--exponent;}
  }
  return {sign | 0x3f800000U | (mantissa&0x7fffffU),exponent};
}
} // namespace unary_log_sigmoid
