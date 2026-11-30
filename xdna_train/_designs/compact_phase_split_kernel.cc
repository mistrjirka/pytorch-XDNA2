#include <aie_api/aie.hpp>
#include <stdint.h>

// Two input rows. The ingress transfers only the first word-aligned C3+pad
// prefix of each pixel; there is no padding channel traffic through the core.
// Each output is an integer permutation of this single read of the four
// phases. The drains scatter the two prefixes into their existing rasters.
extern "C" void compact_phase_split_c3(const uint16_t* __restrict top,
                                       const uint16_t* __restrict bottom,
                                       uint16_t* __restrict output, unsigned width) {
  using Mask = aie::mask<16>;
  const auto zero = aie::zeros<uint16_t,16>();
  auto* compact = output + width * 16;
  for (unsigned x=0; x<width; ++x) {
    aie::vector<uint16_t,16> v;
    v.insert(0,aie::load_v<8>(top+x*8));
    v.insert(1,aie::load_v<8>(bottom+x*8));
    aie::store_v(output+x*16, aie::select(zero,v,Mask::from_uint32(0x7777)));
    auto p=aie::select(zero,v,Mask::from_uint32(0x0007));
    p=aie::select(p,aie::shuffle_down(v,1),Mask::from_uint32(0x0038));
    p=aie::select(p,aie::shuffle_down(v,2),Mask::from_uint32(0x01c0));
    p=aie::select(p,aie::shuffle_down(v,3),Mask::from_uint32(0x0e00));
    aie::store_v(compact+x*16,p);
  }
}
