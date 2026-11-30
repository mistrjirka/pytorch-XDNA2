#pragma once
#include "float_loss_bits.h"

// Ordered binary64 BN statistics using integer RNE arithmetic. No FP64 or
// 128-bit integer operations. Counts outside [1, 2^20] and, unless explicitly
// enabled, nonfinite partials are rejected without changing the output. All intermediate nonzero binary64
// values must be normal; callers must reject data outside the FP32-partial
// domain if they cannot guarantee that condition.
namespace bn_stats_bits {
namespace detail {
struct value { uint64_t m; int e; bool neg; }; // m has bit 52 set
inline uint64_t jam(uint64_t x, unsigned n) {
  if (!n) return x;
  if (n >= 64) return x != 0;
  return (x >> n) | ((x << (64-n)) != 0);
}
inline value round(uint64_t x, int e, bool neg) {
  if (!x) return {0,0,false};
  while (x >= (uint64_t(1)<<56)) { x=jam(x,1); ++e; }
  while (x < (uint64_t(1)<<55)) { x<<=1; --e; }
  uint64_t m=x>>3, tail=x&7;
  if (tail>4 || (tail==4 && (m&1))) ++m;
  if (m==(uint64_t(1)<<53)) { m>>=1; ++e; }
  return {m,e,neg};
}
inline value add(value a, value b) {
  if (!a.m) return b;
  if (!b.m) return a;
  if (a.e < b.e || (a.e==b.e && a.m<b.m)) { value t=a; a=b; b=t; }
  uint64_t x=a.m<<3, y=jam(b.m<<3, unsigned(a.e-b.e));
  return round(a.neg==b.neg ? x+y : x-y, a.e, a.neg);
}
inline value multiply(value a, value b) {
  if (!a.m || !b.m) return {0,0,false};
  uint64_t a0=uint32_t(a.m), a1=a.m>>32, b0=uint32_t(b.m), b1=b.m>>32;
  uint64_t p0=a0*b0, p1=a0*b1, p2=a1*b0, p3=a1*b1;
  uint64_t mid=(p0>>32)+uint32_t(p1)+uint32_t(p2);
  uint64_t lo=(mid<<32)|uint32_t(p0);
  uint64_t hi=p3+(p1>>32)+(p2>>32)+(mid>>32);
  unsigned shift=(hi & (uint64_t(1)<<41)) ? 50 : 49;
  uint64_t x=(hi<<(64-shift))|(lo>>shift)|((lo<<(64-shift))!=0);
  return round(x,a.e+b.e+int(shift)-49,a.neg!=b.neg);
}
inline value divide(value a, uint32_t count) {
  if (!a.m) return a;
  const unsigned h=31u-unsigned(__builtin_clz(count));
  uint64_t den=uint64_t(count)<<(52-h), rem=a.m;
  int e=a.e-int(h);
  if (rem<den) { rem<<=1; --e; }
  rem-=den; uint64_t q=1;
  for (unsigned i=0;i<55;++i) { rem<<=1; q<<=1; if(rem>=den) { rem-=den; ++q; } }
  return round(q | uint64_t(rem!=0),e,a.neg);
}
inline bool from_fp32(uint32_t bits, value& out) {
  unsigned e=(bits>>23)&255; uint32_t m=bits&0x7fffff;
  if (e==255) return false;
  if (!e && !m) { out={0,0,false}; return true; }
  int exp=e ? int(e)-127 : -126;
  if (e) m|=0x800000;
  else {
    const unsigned shift=unsigned(__builtin_clz(m))-8;
    m<<=shift;exp-=int(shift);
  }
  out={uint64_t(m)<<29,exp,bool(bits>>31)}; return true;
}
inline bool normal(value v) { return !v.m || (v.e>=-1022 && v.e<=1023); }
inline uint32_t fp32(value v) {
  return float_loss_bits::detail::pack(v.m,v.e-52,v.neg ? 0x80000000u : 0);
}
} // namespace detail
struct result { uint32_t mean_fp32, variance_fp32; uint16_t mean_bf16, variance_bf16; };
// Inputs are the 32 FP32 bit patterns in read_sums order for one channel.
inline bool compute(const uint32_t* sums, const uint32_t* squares, uint32_t count, result& out,
                    bool classify_nonfinite=false) {
  if (!count || count>(1u<<20)) return false;
  detail::value s{0,0,false}, q{0,0,false};
  unsigned sc=0, qc=0; // bit 0: +inf, bit 1: -inf, bit 2: NaN
  for (unsigned i=0;i<32;++i) {
    detail::value a,b;
    if (!detail::from_fp32(sums[i],a)) {
      sc |= (sums[i]&0x7fffff) ? 4 : ((sums[i]>>31) ? 2 : 1);
      a={0,0,false};
    }
    if (!detail::from_fp32(squares[i],b)) {
      qc |= (squares[i]&0x7fffff) ? 4 : ((squares[i]>>31) ? 2 : 1);
      b={0,0,false};
    }
    if (!classify_nonfinite && (sc || qc)) return false;
    s=detail::add(s,a); q=detail::add(q,b);
    if (!detail::normal(s) || !detail::normal(q)) return false;
  }
  auto m=detail::divide(s,count), v=detail::divide(q,count);
  auto mm=detail::multiply(m,m);
  if (!detail::normal(m) || !detail::normal(v) || !detail::normal(mm)) return false;
  mm.neg=!mm.neg; v=detail::add(v,mm);
  if (!detail::normal(v)) return false;
  if (v.neg) v={0,0,false};
  uint32_t mf=detail::fp32(m), vf=detail::fp32(v);
  if (sc) mf=(sc==1 ? 0x7f800000u : sc==2 ? 0xff800000u : float_loss_bits::nan);
  // std::max(0.0, NaN) returns its first argument. An infinite mean
  // makes the variance expression negative infinity or NaN.
  if (sc || (qc && qc!=1)) vf=0;
  else if (qc==1) vf=0x7f800000u;
  out={mf,vf,fp32_bf16_bits::narrow(mf),fp32_bf16_bits::narrow(vf)};
  return true;
}
} // namespace bn_stats_bits
