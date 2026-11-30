#pragma once
#include "log_sigmoid_gradient_bits.h"
#include "unary_math.h"

namespace unary_log_sigmoid {
// negative records the original input's x<0 predicate. The controller retains
// these bits while it releases X and acquires the actual saved buffer.
__attribute__((noinline)) static void backward(const uint16_t* gradient,const uint16_t* negative,
                                              const uint16_t* buffer,uint16_t* output) {
  using namespace unary_math;
  alignas(64) float g[16],slopes[16],products[16];
  uint32_t derivative[16];
  int exponents[16];
  #pragma clang loop unroll(disable)
  for (unsigned lane=0;lane<16;++lane) {
    const uint32_t q=saved_ratio(buffer[lane]),magnitude=q&0x7fffffffU;
    // 0-(-1*q) makes a positive zero for either signed zero buffer.
    const uint32_t slope=negative[lane] ? one_minus_ratio(q) : (magnitude ? q : 0);
    derivative[lane]=slope;
    const auto gn=product_operand(uint32_t(gradient[lane])<<16),dn=product_operand(slope);
    g[lane]=from_bits(gn.bits);slopes[lane]=from_bits(dn.bits);
    exponents[lane]=gn.exponent+dn.exponent;
  }
  aie::store_v(products,multiply(aie::load_v<16>(g),aie::load_v<16>(slopes)));
  #pragma clang loop unroll(disable)
  for (unsigned lane=0;lane<16;++lane) {
    const uint32_t slope=derivative[lane],dm=slope&0x7fffffffU;
    const uint16_t grad=gradient[lane],gm=grad&0x7fffU;
    const uint16_t sign=(grad&0x8000U)^((slope>>16)&0x8000U);
    if (gm>0x7f80U || dm>0x7f800000U) output[lane]=0x7fc0U;
    else if (gm==0x7f80U || dm==0x7f800000U)
      output[lane]=!gm || !dm ? 0x7fc0U : sign|0x7f80U;
    else if (!gm || !dm) output[lane]=sign;
    else output[lane]=round_result(bits(products[lane]),exponents[lane]);
  }
}
} // namespace unary_log_sigmoid
