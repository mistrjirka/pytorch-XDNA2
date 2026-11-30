#pragma once
#include "exact_float_bits.h"

// Integer IEEE operations keep BF16 subnormals and RNE semantics independent
// of the AIE floating-point flush/rounding mode. No tensor value visits host.
namespace adaptive_pool_bits {
using exact_float_bits::add;
inline uint32_t divide_power2(uint32_t value,unsigned shift) {
  const uint32_t e=(value>>23)&255,f=value&0x7fffff,sign=value&0x80000000;
  if(e==255)return f?0x7fc00000:value;
  if(!shift)return value;
  if(e>shift)return sign|((e-shift)<<23)|f;
  const uint32_t mantissa=f|(e?0x800000:0);
  const unsigned n=e?shift+1-e:shift;
  if(n>=32)return sign;
  const uint32_t kept=mantissa>>n,tail=mantissa&((uint32_t(1)<<n)-1),half=uint32_t(1)<<(n-1);
  return sign|((kept+uint32_t(tail>half || (tail==half && (kept&1)))));
}
inline uint16_t bf16(uint32_t value) {
  if((value&0x7fffffff)>0x7f800000)return 0x7fc0;
  return uint16_t((value+0x7fff+((value>>16)&1))>>16);
}
inline uint16_t divide(uint16_t value,unsigned shift){return bf16(divide_power2(uint32_t(value)<<16,shift));}
inline uint16_t plus(uint16_t a,uint16_t b){return bf16(add(uint32_t(a)<<16,uint32_t(b)<<16));}
// Header words: mode, terms, then (kh, kw) for each of <=64 terms.
// Modes 0/1 carry 64 BF16 lanes; modes 2/3 carry 16 Float lanes.
// Even modes are forward; odd modes are backward. Remaining padding is inert.
template<class DivideInteger>
inline void evaluate(const uint16_t* input,uint16_t* output,DivideInteger divide_integer) {
  const auto scale=[&](uint32_t value,unsigned extent) {
    if(extent && !(extent&(extent-1))) {
      unsigned shift=0;
      while(extent>1){extent>>=1;++shift;}
      return divide_power2(value,shift);
    }
    return divide_integer(value,extent);
  };
  const unsigned mode=input[0],terms=input[1];
  for(unsigned c=0;c<256;++c)output[c]=0;
  if(mode>3 || !terms || terms>64)return;
  if(mode>=2) {
    const auto* values=reinterpret_cast<const uint32_t*>(input+512);
    auto* result=reinterpret_cast<uint32_t*>(output);
    for(unsigned c=0;c<16;++c) {
      uint32_t sum=0;
      for(unsigned t=0;t<terms;++t) {
        const uint32_t value=values[t*16+c];
        sum=add(sum,mode==3?scale(scale(value,input[2+2*t]),input[3+2*t]):value);
      }
      result[c]=mode==3?sum:scale(scale(sum,input[2]),input[3]);
    }
    return;
  }
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
  for(unsigned c=0;c<64;++c) {
    uint32_t sum=0;uint16_t gradient=0;
#if defined(__clang__)
#pragma clang loop unroll(disable) vectorize(disable)
#endif
    for(unsigned t=0;t<terms;++t) {
      const uint16_t value=input[512+t*64+c];
      if(mode) {
        const auto first=bf16(scale(uint32_t(value)<<16,input[2+2*t]));
        gradient=plus(gradient,bf16(scale(uint32_t(first)<<16,input[3+2*t])));
      } else sum=add(sum,uint32_t(value)<<16);
    }
    output[c]=mode?gradient:bf16(scale(scale(sum,input[2]),input[3]));
  }
}
} // namespace adaptive_pool_bits
