#pragma once
#include <stdint.h>
#include <string.h>

namespace gradient_norm_bits {
inline uint32_t bits(float value) {
  uint32_t result;memcpy(&result,&value,sizeof(result));return result;
}
inline float from_bits(uint32_t value) {
  float result;memcpy(&result,&value,sizeof(result));return result;
}
inline float widen(uint16_t value) { return from_bits(uint32_t(value)<<16); }
inline uint32_t shift_sticky(uint32_t value,unsigned shift) {
  if(!shift)return value;
  if(shift>=32)return value?1u:0u;
  return (value>>shift)|uint32_t((value&((uint32_t(1)<<shift)-1))!=0);
}
// Positive FP32 addition, including subnormals. The accelerator's FP32
// arithmetic flushes denormals; integer transport must not discard them.
inline uint32_t add_positive(uint32_t a,uint32_t b) {
  a&=0x7fffffffu;b&=0x7fffffffu;
  if(a>0x7f800000u || b>0x7f800000u)return 0x7fc00000u;
  if(a==0x7f800000u || b==0x7f800000u)return 0x7f800000u;
  if(a<b){const uint32_t swap=a;a=b;b=swap;}
  unsigned ea=a>>23,eb=b>>23;
  const uint32_t ma=(a&0x7fffffu)|(ea?0x800000u:0u);
  const uint32_t mb=(b&0x7fffffu)|(eb?0x800000u:0u);
  if(!ea)ea=1;if(!eb)eb=1;
  uint32_t sum=(ma<<3)+shift_sticky(mb<<3,ea-eb);
  if(sum&0x08000000u){sum=shift_sticky(sum,1);++ea;}
  uint32_t rounded=sum>>3;
  const uint32_t remainder=sum&7u;
  if(remainder>4 || (remainder==4 && (rounded&1)))++rounded;
  if(rounded>=0x1000000u){rounded>>=1;++ea;}
  if(ea>=255)return 0x7f800000u;
  if(ea==1 && rounded<0x800000u)return rounded;
  return (uint32_t(ea)<<23)|(rounded&0x7fffffu);
}
// A BF16 square below FP32's normal range, rounded to integer units of
// 2^-149. Larger squares use the existing vector MAC instead.
inline uint32_t subnormal_square_units(uint16_t value) {
  const unsigned exponent=(value&0x7fffu)>>7;
  if(exponent<52 || exponent>63)return 0;
  const uint32_t mantissa=128u+(value&127u),square=mantissa*mantissa;
  const int shift=int(2*exponent)-119;
  if(shift>=0)return square<<unsigned(shift);
  const unsigned right=unsigned(-shift);
  const uint32_t quotient=square>>right,remainder=square&((uint32_t(1)<<right)-1);
  const uint32_t half=uint32_t(1)<<(right-1);
  return quotient+uint32_t(remainder>half || (remainder==half && (quotient&1)));
}
inline uint32_t units_to_bits(uint32_t value) {
  if(value<0x800000u)return value;
  unsigned high=31u-unsigned(__builtin_clz(value));
  const unsigned shift=high-23;
  uint32_t mantissa=value>>shift;
  if(shift){
    const uint32_t remainder=value&((uint32_t(1)<<shift)-1),half=uint32_t(1)<<(shift-1);
    if(remainder>half || (remainder==half && (mantissa&1)))++mantissa;
  }
  if(mantissa==0x1000000u){mantissa>>=1;++high;}
  return (uint32_t(high-22)<<23)|(mantissa&0x7fffffu);
}
// Host reference for the same FP32-square contract. Device mode 5 uses
// vector MACs for normal products and the checked integer tail above.
inline float square_sum(const uint16_t* values,int count,bool singleton) {
  if(singleton)return widen(values[0]&uint16_t(0x7fff));
  float sum=0.f;
  for(int i=0;i<count;++i){const float value=widen(values[i]);sum+=value*value;}
  return sum;
}
inline float fold(const float* values,int count) {
  uint32_t sum=0;
  for(int i=0;i<count;++i){uint32_t value;memcpy(&value,values+i,sizeof(value));sum=add_positive(sum,value);}
  return from_bits(sum);
}
} // namespace gradient_norm_bits
