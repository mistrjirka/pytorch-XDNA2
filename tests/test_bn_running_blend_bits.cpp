// Standalone host contract: c++ -std=c++17 -O2 -ffp-contract=off
// -Ixdna_train/_designs tests/test_bn_running_blend_bits.cpp -o /tmp/bn-blend && /tmp/bn-blend
#include "bn_running_blend_bits.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <initializer_list>
using namespace bn_running_blend_bits;
static uint32_t raw(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float val(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint16_t bf(float x) {
  uint32_t u=raw(x);
  if ((u&0x7fffffffU)>0x7f800000U) return 0x7fc0;
  return uint16_t((u+0x7fffU+((u>>16)&1))>>16);
}
static float f(uint16_t u) { return val(uint32_t(u)<<16); }
static float rounded(float x) { return f(bf(x)); }
static void check(uint16_t mean,uint16_t var,uint16_t rm,uint16_t rv,uint32_t count,uint16_t mom) {
  float v=f(var);
  float un=count>1 ? float(double(v)*double(count)/double(count-1)) : v;
  uint32_t got=unbiased(var,count), want=raw(un);
  if ((want&0x7fffffffU)>0x7f800000U) want=float_loss_bits::nan;
  if (got!=want) { std::fprintf(stderr,"unbiased %04x %u: %08x != %08x\n",var,count,got,want); std::abort(); }
  float m=f(mom), keep=rounded(1.0f-m);
  uint16_t em=bf(rounded(m*f(mean))+rounded(keep*f(rm)));
  uint16_t ev=bf(rounded(m*un)+rounded(keep*f(rv)));
  result actual{};
  if (!blend(mean,var,rm,rv,count,mom,actual)) std::abort();
  if (actual.mean!=em || actual.variance!=ev) {
    std::fprintf(stderr,"blend %04x %04x %04x %04x %u %04x: %04x %04x != %04x %04x\n",mean,var,rm,rv,count,mom,actual.mean,actual.variance,em,ev); std::abort();
  }
}
int main() {
  if (!std::numeric_limits<float>::is_iec559 || !std::numeric_limits<double>::is_iec559) return 2;
  const uint16_t edge[]={0,0x8000,1,0x8001,0x007f,0x0080,0x3e80,0x3f00,0x3f01,0x3f80,0xbf80,0x4000,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc1,0xff81};
  const uint32_t counts[]={0,1,2,3,7,127,128,129,65535,1048575,max_count};
  for (auto v:edge) for(auto m:edge) for(auto n:counts) check(m,v,0xbf01,0x3f81,n,0x3dcd);
  // Explicit BF16 midpoint and adjacent FP32 values, both parity directions.
  for (uint32_t x: {0x3f808000u,0x3f818000u,0xbf808000u,0xbf818000u}) {
    if (bf(val(x-1)) == bf(val(x+1))) std::abort();
    if (bf(val(x)) != bf(val((x&0x10000u)?x+1:x-1))) std::abort();
  }
  // The final mean add lands on an even/odd BF16 midpoint or either side.
  for (uint16_t batch: {uint16_t(0x3f80),uint16_t(0x3f81),uint16_t(0x3f82),uint16_t(0x3f83)})
    check(batch,0x3f80,0x3f80,0x3f80,128,0x3f00);
  result untouched{0x1234,0x5678};
  if (blend(0,0,0,0,max_count+1,0,untouched) || untouched.mean!=0x1234 || untouched.variance!=0x5678) std::abort();
  uint32_t state=17;
  auto next=[&](){state=state*1664525u+1013904223u;return state;};
  for(unsigned i=0;i<200000;++i) {
    uint16_t a=next()>>16,b=next()>>16,c=next()>>16,d=next()>>16,m=next()>>16;
    uint32_t n=next()%(max_count+1);
    check(a,b,c,d,n,m);
  }
  std::puts("tracked BN blend host contract OK");
}
