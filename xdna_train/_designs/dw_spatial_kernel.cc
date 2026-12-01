#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned samples=16, ci=32, co=8, phase_values=ci*co;
}
extern "C" {
void reset_spatial_dw(float* acc) {
  for (unsigned j=0;j<2*phase_values;j+=16)
    aie::store_v(acc+j,aie::zeros<float,16>());
}

// Same reduction and block-float contraction as dw_map_window, for one
// eight-channel Co lane group and one spatial tap of the pair.
void spatial_dw_step(const bfloat16* x,const bfloat16* dy,float* acc,int32_t phase,int32_t live) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto load_panel=[](const bfloat16* base,int32_t rows) {
    auto in=aie::load_v<64>(base);
    if(rows>=8) return in;
    const uint64_t mask=rows<=0 ? 0 : (uint64_t(1)<<(rows*8))-1;
    return aie::select(aie::zeros<bfloat16,64>(),in,aie::mask<64>::from_uint32(uint32_t(mask),uint32_t(mask>>32)));
  };
  aie::accum<accfloat,64> d0,d1;
  d0=aie::transpose(load_panel(dy,live),8,8);
  d1=aie::transpose(load_panel(dy+64,live-8),8,8);
  const aie::block_vector<bfp16ebs8,64> b0(::to_v64bfp16ebs8(d0)),b1(::to_v64bfp16ebs8(d1));
  for(unsigned i=0;i<ci/8;++i) {
    const auto* src=x+i*samples*8;
    auto* out=acc+phase*phase_values+i*64;
    aie::accum<accfloat,64> x0,x1;
    x0=aie::transpose(load_panel(src,live),8,8);
    x1=aie::transpose(load_panel(src+64,live-8),8,8);
    aie::accum<accfloat,64> sum(aie::load_v<64>(out));
    sum=mac_8x8_8x8T(aie::block_vector<bfp16ebs8,64>(::to_v64bfp16ebs8(x0)),b0,sum);
    sum=mac_8x8_8x8T(aie::block_vector<bfp16ebs8,64>(::to_v64bfp16ebs8(x1)),b1,sum);
    aie::store_v(out,sum.to_vector<float>());
  }
  aie::set_rounding(saved);
}

// The two BF16 tap lanes occupy one shim-addressable word. Store a compact
// Co/Ci/tap-pair tile so DMA writes the unchanged logical gradient order.
void publish_spatial_dw(float* acc) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  alignas(64) bfloat16 output[2*phase_values];
  for(unsigned i=0;i<ci/8;++i) {
    const auto at=i*64;
    const aie::accum<accfloat,64> lo(aie::load_v<64>(acc+at)),hi(aie::load_v<64>(acc+at+phase_values));
    auto a=aie::transpose(lo.to_vector<bfloat16>(),8,8);
    auto b=aie::transpose(hi.to_vector<bfloat16>(),8,8);
    for(unsigned j=0;j<4;++j) {
      auto* out=output+(2*j*ci+i*8)*2;
      auto lanes=aie::interleave_zip(aie::vector_cast<int16_t>(a.extract<16>(j)),
                                     aie::vector_cast<int16_t>(b.extract<16>(j)),1);
      aie::store_v(out,aie::vector_cast<bfloat16>(lanes.first));
      aie::store_v(out+ci*2,aie::vector_cast<bfloat16>(lanes.second));
    }
  }
  auto* dst=reinterpret_cast<bfloat16*>(acc);
  for(unsigned i=0;i<2*phase_values;i+=32)
    aie::store_v(dst+i,aie::load_v<32>(output+i));
  aie::set_rounding(saved);
}
}
