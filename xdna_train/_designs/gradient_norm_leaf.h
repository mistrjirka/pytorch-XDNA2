#pragma once
#include <aie_api/aie.hpp>
#include "gradient_norm_bits.h"

namespace gradient_norm_bits {
// The original 256-value leaf. Keep the existing vector MAC/reduce order
// and accumulate subnormal squares in integer units before the final add.
template <uint32_t (*Add)(uint32_t, uint32_t) = add_positive>
inline uint32_t vector_leaf(const uint16_t* source,int count) {
  alignas(64) uint16_t data[256];
  uint32_t tiny_units=0;
  bool nan=false,infinite=false;
  #pragma clang loop unroll(disable)
  for(int i=0;i<256;++i) {
    const uint16_t value=i<count?source[i]:0;
    const unsigned magnitude=value&0x7fffu,exponent=magnitude>>7;
    if(exponent==255){nan=nan || magnitude>0x7f80u;infinite=infinite || magnitude==0x7f80u;data[i]=0;}
    else if(exponent<=63){tiny_units+=subnormal_square_units(value);data[i]=0;}
    else data[i]=value;
  }
  auto sum = aie::zeros<accfloat,64>();
  for(int i=0;i<4;++i) {
    const auto value=aie::load_v<64>(reinterpret_cast<const bfloat16*>(data)+i*64);
    sum=aie::mac(sum,value,value);
  }
  const auto normal=__builtin_bit_cast(uint32_t,aie::reduce_add(sum.template to_vector<float>()));
  const auto combined=Add(normal,units_to_bits(tiny_units));
  return nan?0x7fc00000u:infinite?0x7f800000u:combined;
}
} // namespace gradient_norm_bits
