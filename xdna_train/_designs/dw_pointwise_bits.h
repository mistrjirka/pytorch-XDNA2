#pragma once
#include <stdint.h>

// Exact integer binary32 arithmetic for the dW input's BF16 pointwise
// boundary. A product has at most 8 + 24 significant bits, so no lane needs
// a double-width significand. Ops supplies fixed shifts, wrapping arithmetic,
// comparisons and lane selection; all shifts in the backend are uniform.
namespace dw_pointwise_bits {

enum class Activation { Relu, Leaky };

template<class Ops>
struct Transform {
  using V = typename Ops::Value;
  using M = typename Ops::Mask;
  static constexpr uint32_t inf = 0x7f800000, nan = 0x7fc00000, sign_bit = 0x80000000;

  static inline V c(uint32_t x) { return Ops::constant(x); }
  static inline V add(V a, V b) { return Ops::add(a,b); }
  static inline V sub(V a, V b) { return Ops::sub(a,b); }
  static inline V bits(V a, uint32_t mask) { return Ops::bits(a,mask); }
  static inline M eq(V a, V b) { return Ops::equal(a,b); }
  static inline M lt(V a, V b) { return Ops::less(a,b); }
  static inline V choose(M mask, V yes, V no) { return Ops::select(mask,yes,no); }
  static inline V hi(V a, unsigned n) { return Ops::right(a,n); }
  static inline V lo(V a, unsigned n) { return Ops::left(a,n); }
  static inline V abs(V a) { return bits(a,~sign_bit); }
  static inline M inv(M a) { return Ops::invert(a); }
  static inline M negative(V a) { return inv(eq(hi(a,31),c(0))); }
  static inline M signs_differ(V a,V b) { return inv(eq(hi(a,31),hi(b,31))); }
  static inline V exponent(V magnitude) { return hi(magnitude,23); }
  static inline V nonzero_exp(V e) { return choose(eq(e,c(0)),c(1),e); }

  // Normalize a nonzero 32-bit significand. For zero, the count is 31
  // and the result is zero, which the caller selects separately.
  template<unsigned Shift>
  static inline void normalize_step(V& value,V& count) {
    const M take = eq(hi(value,32-Shift),c(0));
    value = choose(take,lo(value,Shift),value);
    count = choose(take,add(count,c(Shift)),count);
    if constexpr (Shift>1) normalize_step<Shift/2>(value,count);
  }

  // Shift with a sticky bit as in exact_float_bits::jam. Convert each
  // lane's shift count into a conditional sequence of fixed lane shifts.
  template<unsigned Shift>
  static inline void jam_step(V& value,V& distance,M& sticky) {
    const M take = inv(lt(distance,c(Shift)));
    const V shifted = hi(value,Shift);
    sticky = sticky | (take & inv(eq(value,lo(shifted,Shift))));
    value = choose(take,shifted,value);
    distance = choose(take,sub(distance,c(Shift)),distance);
    if constexpr (Shift>1) jam_step<Shift/2>(value,distance,sticky);
  }
  static inline V jam(V value,V distance) {
    const M wide = inv(lt(distance,c(32)));
    const V wide_value = choose(eq(value,c(0)),c(0),c(1));
    M sticky = lt(c(0),c(0));
    jam_step<16>(value,distance,sticky);
    const V set = choose(sticky & eq(bits(value,1),c(0)),add(value,c(1)),value);
    return choose(wide,wide_value,set);
  }

  static inline V significand(V mag,V e,uint32_t fraction,uint32_t hidden) {
    return add(bits(mag,fraction),choose(eq(e,c(0)),c(0),c(hidden)));
  }
  static inline V round(V value,unsigned dropped) {
    // Compute the increment separately: value may use all 32 bits.
    const V retained = hi(value,dropped);
    const uint32_t half = 1u << (dropped-1);
    const V tail = bits(value,2*half-1);
    const M up = lt(c(half),tail) | (eq(tail,c(half)) & inv(eq(bits(retained,1),c(0))));
    return choose(up,add(retained,c(1)),retained);
  }

  // x is a BF16 widened to FP32 bits. The complete IEEE FP32 product is
  // represented even for denormals, zeros, infinities and NaNs. Bias the
  // intermediate exponent by 256 to keep every comparison unsigned.
  static inline V multiply(V x,V scale) {
    const V a=abs(x), b=abs(scale);
    const V ea=exponent(a), eb=exponent(b);
    const V am=significand(hi(a,16),ea,127,128);
    const V bm=significand(b,eb,0x7fffff,0x800000);
    const V sign=choose(signs_differ(x,scale),c(sign_bit),c(0));
    V p=Ops::multiply(am,bm), leading=c(0);
    normalize_step<16>(p,leading);
    const V exp=sub(add(add(nonzero_exp(ea),nonzero_exp(eb)),c(130)),leading);
    const M denormal=lt(exp,c(257));
    const V shift=choose(denormal,sub(c(257),exp),c(0));
    const V rounded=round(jam(p,shift),8);
    const V e=choose(denormal,c(0),sub(exp,c(257)));
    const V mag=add(lo(e,23),rounded);
    const M is_inf=eq(a,c(inf)) | eq(b,c(inf));
    const M zero=eq(a,c(0)) | eq(b,c(0));
    const M is_nan=lt(c(inf),a) | lt(c(inf),b) | (is_inf & zero);
    const V finite=choose(zero,c(0),choose(inv(lt(exp,c(511))) | lt(c(inf),mag),c(inf),mag));
    return choose(is_nan,c(nan),add(sign,choose(is_inf,c(inf),finite)));
  }

  static inline V sum(V x,V y) {
    const M swap=lt(abs(x),abs(y));
    const V a=choose(swap,y,x), b=choose(swap,x,y);
    const V ax=abs(a), bx=abs(b);
    const M opposite=signs_differ(a,b);
    const V ea=exponent(ax), eb=exponent(bx);
    V e=nonzero_exp(ea);
    const V p=lo(significand(ax,ea,0x7fffff,0x800000),7);
    const V q=jam(lo(significand(bx,eb,0x7fffff,0x800000),7),sub(e,nonzero_exp(eb)));
    V s=choose(opposite,sub(p,q),add(p,q));
    const M carry=negative(s), cancellation=eq(s,c(0));
    s=choose(carry,jam(s,c(1)),s);
    e=choose(carry,add(e,c(1)),e);
    // Exact subtraction can cancel. Normalize no further than exponent 1.
    V normalized=s, leading=c(0);
    normalize_step<16>(normalized,leading);
    const V want=choose(eq(leading,c(0)),c(0),sub(leading,c(1)));
    V shift=choose(lt(want,e),want,sub(e,c(1)));
    e=sub(e,shift);
    left_step<16>(s,shift);
    const V rounded=round(s,7);
    const V exponent_bits=choose(lt(rounded,c(0x800000)),c(0),lo(sub(e,c(1)),23));
    const V mag=add(exponent_bits,rounded);
    const V signed_mag=add(bits(a,sign_bit),choose(lt(c(inf),mag),c(inf),mag));
    const V zero_b=choose(eq(ax,c(0)),choose(negative(a)&negative(b),c(sign_bit),c(0)),a);
    const M is_nan=lt(c(inf),ax) | (eq(bx,c(inf)) & opposite);
    return choose(is_nan,c(nan),choose(eq(ax,c(inf)),a,
        choose(eq(bx,c(0)),zero_b,choose(cancellation,c(0),signed_mag))));
  }

  template<unsigned Shift>
  static inline void left_step(V& value,V& distance) {
    const M take=inv(lt(distance,c(Shift)));
    value=choose(take,lo(value,Shift),value);
    distance=choose(take,sub(distance,c(Shift)),distance);
    if constexpr (Shift>1) left_step<Shift/2>(value,distance);
  }

  static inline V narrow(V x) {
    return choose(lt(c(inf),abs(x)),c(0x7fc0),round(x,16));
  }

  template<Activation Act>
  static inline V apply(V input,V scale,V shift,V slope) {
    const V v=narrow(sum(multiply(lo(input,16),scale),shift));
    if constexpr (Act == Activation::Relu) {
      // A BF16 negative nonzero is cleared; -0 and canonical NaN pass.
      return choose(lt(c(0x8000),v),c(0),v);
    } else {
      const M positive=lt(c(0),v) & inv(lt(c(0x7f80),v));
      return choose(positive,v,narrow(multiply(lo(v,16),slope)));
    }
  }
};

}  // namespace dw_pointwise_bits
