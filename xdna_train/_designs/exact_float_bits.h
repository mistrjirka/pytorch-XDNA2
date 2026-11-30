#pragma once
#include <stdint.h>
#include "fp32_bf16_bits.h"
#include "gradient_norm_bits.h"

// Isolated scalar preparation for original Float loss ops; no engine/packet ABI.
// All arithmetic, including polynomial evaluation, is integer IEEE binary32.
// No dependence on device FTZ, native float rounding, libm, or FP64 support.
namespace exact_float_bits {
using gradient_norm_bits::bits;
using gradient_norm_bits::from_bits;
inline uint32_t jam(uint32_t value,unsigned shift) {
  if(!shift)return value;
  if(shift>=32)return uint32_t(value!=0);
  return (value>>shift)|uint32_t((value<<(32-shift))!=0);
}
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t add(uint32_t a,uint32_t b) {
  constexpr uint32_t sign_bit=0x80000000u, infinity=0x7f800000u;
  uint32_t x=a&~sign_bit,y=b&~sign_bit;
  if(x<y) {
    const uint32_t m=x;x=y;y=m;
    const uint32_t bits=a;a=b;b=bits;
  }
  const uint32_t opposite=(a^b)&sign_bit, sign=a&sign_bit;
  if(x>=infinity) return (x>infinity || (y==infinity && opposite))?0x7fc00000u:a;
  if(!y) return x?a:(a&b);

  // Exponent field 0 and 1 have the same scale; only normals have the
  // hidden bit. Align with seven rounding/sticky bits without separately
  // normalizing subnormal inputs.
  unsigned e=x>>23, f=y>>23;
  const uint32_t p=((x&0x7fffffu)|(e?0x800000u:0))<<7;
  const uint32_t q=((y&0x7fffffu)|(f?0x800000u:0))<<7;
  e+=!e;f+=!f;
  const uint32_t aligned=jam(q,e-f);
  uint32_t s=opposite?p-aligned:p+aligned;
  if(!s)return 0;
  if(s&0x80000000u) {s=jam(s,1);++e;}
  else {
    const unsigned leading=unsigned(__builtin_clz(s))-1;
    const unsigned shift=leading<e?leading:e-1;
    s<<=shift;e-=shift;
  }
  // Add 63 for ties-to-even, plus the retained LSB to round odd ties up.
  const uint32_t rounded=(s+63u+((s>>7)&1u))>>7;
  // Subtract the hidden bit from the exponent field only for a normal;
  // addition naturally handles carry into the next exponent or infinity.
  const uint32_t exponent=rounded>=0x800000u?(e-1)<<23:0;
  const uint32_t mag=exponent+rounded;
  return sign|(mag<infinity?mag:infinity);
}
using fp32_bf16_bits::narrow;
inline uint32_t sub(uint32_t a,uint32_t b) { return add(a,b^0x80000000u); }
constexpr uint32_t nan=0x7fc00000u,inf=0x7f800000u,one=0x3f800000u;

namespace detail {
// Finite nonzero operands only: value = mantissa * 2^(exponent-23).
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t normalize(uint32_t a,int& exponent) {
  const unsigned e=(a>>23)&255u;
  uint32_t m=(a&0x7fffffu)|(e?0x800000u:0u);
  exponent=e?int(e)-127:-126;
  const unsigned shift=unsigned(__builtin_clz(m))-8;
  exponent-=int(shift);
  return m<<shift;
}
// Exact nonnegative integer * power of two -> binary32 RNE, gradual underflow.
// Internal callers supply at most 48 significant bits, power in [-344,208].
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t pack(uint64_t m,int power,uint32_t sign=0) {
  if(!m)return sign;
  const uint32_t top=uint32_t(m>>32);
  const unsigned high=top ? 63u-unsigned(__builtin_clz(top))
                          : 31u-unsigned(__builtin_clz(uint32_t(m)));
  const int exponent=int(high)+power;
  if(exponent>127)return sign|inf;
  int shift=int(high)-23;
  if(power+shift< -149)shift=-149-power;
  uint64_t rounded;
  if(shift>0) {
    if(shift>=64)return sign;
    rounded=m>>unsigned(shift);
    const uint64_t tail=m&((uint64_t(1)<<unsigned(shift))-1);
    const uint64_t half=uint64_t(1)<<unsigned(shift-1);
    if(tail>half || (tail==half && (rounded&1)))++rounded;
  } else rounded=m<<unsigned(-shift);
  if(!rounded)return sign;
  int e=power+shift+23;
  if(rounded>=0x1000000u){rounded>>=1;++e;}
  if(e>127)return sign|inf;
  if(rounded<0x800000u)return sign|uint32_t(rounded);
  return sign|(uint32_t(e+127)<<23)|(uint32_t(rounded)&0x7fffffu);
}
inline uint32_t integer(unsigned n) { return pack(n,0); }
} // namespace detail

// IEEE round-to-nearest-even for all binary32 operands. NaNs canonicalize;
// zero/Inf invalid products and 0/0, Inf/Inf return canonical quiet NaN.
// Multiplication/division signs (including underflow zero) are XOR signs.
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t multiply(uint32_t a,uint32_t b) {
  const uint32_t x=a&0x7fffffffu,y=b&0x7fffffffu,sign=(a^b)&0x80000000u;
  if(x>inf || y>inf)return nan;
  if(x==inf || y==inf)return (!x || !y)?nan:(sign|inf);
  if(!x || !y)return sign;
  int ea,eb;const uint32_t ma=detail::normalize(x,ea),mb=detail::normalize(y,eb);
  return detail::pack(uint64_t(ma)*mb,ea+eb-46,sign);
}
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t divide(uint32_t a,uint32_t b) {
  const uint32_t x=a&0x7fffffffu,y=b&0x7fffffffu,sign=(a^b)&0x80000000u;
  if(x>inf || y>inf || (!x && !y) || (x==inf && y==inf))return nan;
  if(x==inf || !y)return sign|inf;
  if(!x || y==inf)return sign;
  int ea,eb;uint32_t ma=detail::normalize(x,ea);const uint32_t mb=detail::normalize(y,eb);
  int e=ea-eb;if(ma<mb){ma<<=1;--e;}
  // Restoring division: 27 quotient bits plus sticky, no 64-bit division ABI.
  uint32_t q=1,rem=ma-mb;
  for(unsigned i=0;i<26;++i){rem<<=1;q<<=1;if(rem>=mb){rem-=mb;++q;}}
  return detail::pack(q|uint32_t(rem!=0),e-26,sign);
}
// The count is an exact uint32, not a prematurely rounded FP32 denominator.
// Needed by means when a count is not representable in binary32.
inline uint32_t divide_integer(uint32_t a,uint32_t count) {
  const uint32_t x=a&0x7fffffffu,sign=a&0x80000000u;
  if(x>inf || (!x && !count))return nan;
  if(x==inf || !count)return sign|inf;
  if(!x)return sign;
  int e;const uint32_t m=detail::normalize(x,e);
  const unsigned high=31u-unsigned(__builtin_clz(count));
  // Normalize numerator/denominator with exact 64-bit shifts, then generate
  // guard/round/sticky bits; denominator may have all 32 significant bits.
  uint64_t rem=uint64_t(m)<<high,den=uint64_t(count)<<23;
  e-=int(high);if(rem<den){rem<<=1;--e;}
  rem-=den;uint32_t q=1;
  for(unsigned i=0;i<26;++i){rem<<=1;q<<=1;if(rem>=den){rem-=den;++q;}}
  return detail::pack(q|uint32_t(rem!=0),e-26,sign);
}

// exp(x) ONLY for x<=0: positive inputs (including +Inf) -> quiet NaN.
// NaN -> quiet NaN; +/-0 -> 1; -Inf -> +0. Outputs include subnormals.
// Split-ln2 range reduction gives |r| <= approximately ln2/2. Degree-10
// Taylor remainder there is <3.1e-13 before binary32 evaluation errors.
// Transcendentals are approximations, NOT claimed correctly rounded.
// Focused CPU checks enforce <=4 output ULP over [-104,0], including tiny
// outputs. This is a tested accuracy envelope, not an exhaustive proof.
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t exp_nonpositive(uint32_t x) {
  const uint32_t a=x&0x7fffffffu;
  if(a>inf || (!(x>>31) && a))return nan;
  if(!a)return one;
  if(a==inf || a>=bits(104.0f))return 0;
  // RNE integer n for |x|/ln2. This value is normal and <151.
  const uint32_t v=add(multiply(a,bits(1.4426950408889634f)),bits(0.5f));
  const int ve=int((v>>23)&255)-127;
  const unsigned n=ve<0?0:((v&0x7fffffu)|0x800000u)>>unsigned(23-ve);
  const uint32_t nf=detail::integer(n);
  uint32_t r=add(x,multiply(nf,bits(0.693145751953125f)));
  r=add(r,multiply(nf,bits(1.428606765330187e-6f)));
  uint32_t p=bits(1.0f/3628800.0f);
  p=add(bits(1.0f/362880.0f),multiply(r,p));
  p=add(bits(1.0f/40320.0f),multiply(r,p));
  p=add(bits(1.0f/5040.0f),multiply(r,p));
  p=add(bits(1.0f/720.0f),multiply(r,p));
  p=add(bits(1.0f/120.0f),multiply(r,p));
  p=add(bits(1.0f/24.0f),multiply(r,p));
  p=add(bits(1.0f/6.0f),multiply(r,p));
  p=add(bits(0.5f),multiply(r,p));
  p=add(one,multiply(r,p));p=add(one,multiply(r,p));
  int e;const uint32_t m=detail::normalize(p,e);
  return detail::pack(m,e-23-int(n));
}

// Natural log for positive binary32 reduction sums (also handles subnormals).
// +/-0 -> -Inf; negative nonzero -> quiet NaN; +Inf -> +Inf; NaN -> quiet
// NaN; log(1) -> exact +0. Normalize m into [sqrt(.5),sqrt(2)] and evaluate
// 2*atanh((m-1)/(m+1)) through z^17. Truncation error <4e-16; software
// binary32 evaluation dominates. Tested <=4 ULP and <=2e-13 absolute for
// |x-1|<=1e-6. No correct-rounding or integrated-loss accuracy claim.
#ifdef XDNA_FLOAT_LOSS_SHARED
XDNA_FLOAT_LOSS_SHARED
#endif
inline uint32_t log_positive(uint32_t x) {
  const uint32_t a=x&0x7fffffffu;
  if(a>inf)return nan;
  if(!a)return 0xff800000u;
  if(x>>31)return nan;
  if(a==inf)return inf;
  if(x==one)return 0;
  int e;uint32_t m=detail::normalize(x,e);
  m=one|(m&0x7fffffu);
  if(m>bits(1.4142135623730951f)){m-=0x800000u;++e;}
  const uint32_t z=divide(sub(m,one),add(m,one)),z2=multiply(z,z);
  uint32_t p=bits(1.0f/17.0f);
  for(int k=15;k>=3;k-=2)p=add(divide(one,detail::integer(unsigned(k))),multiply(z2,p));
  const uint32_t l=multiply(bits(2.0f),multiply(z,add(one,multiply(z2,p))));
  const uint32_t ef=detail::integer(unsigned(e<0?-e:e))|(e<0?0x80000000u:0u);
  return add(add(multiply(ef,bits(0.693145751953125f)),l),
             multiply(ef,bits(1.428606765330187e-6f)));
}
} // namespace exact_float_bits
