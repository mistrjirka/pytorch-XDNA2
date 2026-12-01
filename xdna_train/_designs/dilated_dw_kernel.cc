#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned ci=8, co=4, taps=9;
using bf=bfloat16;
using Block=aie::block_vector<bfp16ebs8,64>;

// Eight pixel rows with eight channels, in the same reduction-axis order
// as dw_map_window. The four real dY channels occupy the low half.
inline Block quant(aie::vector<bf,64> panel) {
  aie::accum<accfloat,64> transposed;
  transposed=aie::transpose(panel,8,8);
  return Block(::to_v64bfp16ebs8(transposed));
}
}

extern "C" void dilated_gradient(const bf* x,const bf* dy,bf* g,int batch,int h,int w,int spacing) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  const int pitch=w+2,area=(h+2)*pitch;
  alignas(64) bf coeff[taps][64];
  for(int tap=0;tap<int(taps);++tap) {
    const int dy0=(tap/3-1)*spacing,dx0=(tap%3-1)*spacing;
    auto sum=aie::accum<accfloat,64>(aie::zeros<float,64>());
    for(int n=0;n<batch;++n) {
      for(int y=std::max(0,-dy0);y<std::min(h,h-dy0);++y) {
        const int xr=n*area+(1+y+dy0)*pitch+1+dx0;
        const int dr=n*area+(1+y)*pitch+1;
        const int start=std::max(0,-dx0),end=std::min(w,w-dx0);
        for(int p=start;p<end;p+=8) {
          // Width >= 8 and the resident trailing gutter row make the
          // whole eight-pixel vector load safe at the end of a run.
          auto xpanel=aie::load_unaligned_v<64>(x+(xr+p)*ci,8);
          auto g4=aie::load_unaligned_v<32>(dy+(dr+p)*co,4);
          if (p+8>end) {
            const auto live=end-p;
            const auto xm=(uint64_t{1}<<(live*8))-1;
            const auto gm=(uint32_t{1}<<(live*4))-1;
            xpanel=aie::select(aie::zeros<bf,64>(),xpanel,aie::mask<64>::from_uint32(uint32_t(xm),uint32_t(xm>>32)));
            g4=aie::select(aie::zeros<bf,32>(),g4,aie::mask<32>::from_uint32(gm));
          }
          const auto halves=aie::interleave_zip(g4,aie::zeros<bf,32>(),co);
          sum=mac_8x8_8x8T(quant(xpanel),quant(aie::concat(halves.first,halves.second)),sum);
        }
      }
    }
    aie::store_v(coeff[tap],aie::transpose(sum.to_vector<bf>(),8,8));
  }
  // One bounded coefficient microtile; the drain writes the unchanged
  // Co/Ci/tap order, avoiding an odd-tap halfword reformat of the whole dW.
  for(unsigned o=0;o<co;++o)
    for(unsigned i=0;i<ci;++i)
      for(unsigned tap=0;tap<taps;++tap)g[(o*ci+i)*taps+tap]=coeff[tap][o*8+i];
  aie::set_rounding(saved);
}
