#include <aie_api/aie.hpp>
#include "dw_pointwise_bits.h"

namespace {
constexpr unsigned lanes = 16;
struct Tile {
  using Value = aie::vector<uint32_t,lanes>;
  using Mask = aie::mask<lanes>;
  static inline Value constant(uint32_t n) { return aie::broadcast<uint32_t,lanes>(n); }
  static inline Value add(const Value& a,const Value& b) { return aie::add(a,b); }
  static inline Value sub(const Value& a,const Value& b) { return aie::sub(a,b); }
  static inline Value bits(const Value& a,uint32_t mask) { return aie::bit_and(mask,a); }
  static inline Mask equal(const Value& a,const Value& b) { return aie::eq(a,b); }
  static inline Mask less(const Value& a,const Value& b) { return aie::lt(a,b); }
  static inline Mask invert(const Mask& m) { return ~m; }
  static inline Value select(const Mask& m,const Value& yes,const Value& no) { return aie::select(no,yes,m); }
  static inline Value right(const Value& a,unsigned n) { return aie::logical_downshift(a,n); }
  static inline Value left(const Value& a,unsigned n) { return aie::upshift(a,n); }
  static inline Value multiply(const Value& a,const Value& b) { return aie::mul(a,b).template to_vector<uint32_t>(0); }
};

using Transform=dw_pointwise_bits::Transform<Tile>;
constexpr auto activation =
#ifdef DW_POINTWISE_LEAKY
    dw_pointwise_bits::Activation::Leaky;
#else
    dw_pointwise_bits::Activation::Relu;
#endif
}

// One tile's 16 BF16 lanes at the pointwise boundary. No state or float
// arithmetic is inherited from a preceding worker. Guard/tail masking is
// owned by the caller, after applying the affine and activation.
extern "C" void
#ifdef DW_POINTWISE_LEAKY
dw_pointwise_leaky16
#else
dw_pointwise_relu16
#endif
    (const uint16_t* __restrict input,const uint32_t* __restrict scale,
     const uint32_t* __restrict shift,uint16_t* __restrict output,uint32_t slope) {
  const auto saved_sat = aie::swap_saturation(aie::saturation_mode::none);
  const auto v=aie::unpack(aie::load_v<lanes>(input));
  const auto s=aie::load_v<lanes>(scale), b=aie::load_v<lanes>(shift);
  const auto result=Transform::apply<activation>(v,s,b,Tile::constant(slope));
  aie::accum<acc64,lanes> bits;
  bits.from_vector(result);
  aie::store_v(output,bits.to_vector<uint16_t>(0));
  aie::set_saturation(saved_sat);
}
