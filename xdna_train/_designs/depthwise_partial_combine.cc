#include <aie_api/aie.hpp>
#include "depthwise_partial_order.h"

extern "C" void depthwise_partial_combine(const float* p,bfloat16* g) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  using V=aie::vector<float,16>;
  alignas(32) bfloat16 result[9][16];
  constexpr int band=9*16;
  for(int t=0;t<9;++t) {
    const auto* v=p+16*t;
    auto sum=depthwise_dw::combine(aie::load_v<16>(v),aie::load_v<16>(v+band),
                           aie::load_v<16>(v+2*band),aie::load_v<16>(v+3*band),
                           [](const V& a,const V& b){return aie::add(a,b);});
    aie::accum<accfloat,16> a;
    a.from_vector(sum);
    aie::store_v(result[t],a.to_vector<bfloat16>());
  }
  for(int t=0;t<9;++t) for(int lane=0;lane<16;++lane)
    g[lane*9+t]=result[t][lane];
  aie::set_rounding(saved);
}
