#include "../xdna_train/_designs/bn_stats_bits.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <cstdio>

static float f32(uint32_t x) { float f; std::memcpy(&f,&x,4); return f; }
static uint32_t bits(float f) { uint32_t x; std::memcpy(&x,&f,4); return x; }
static void check(const uint32_t* a, const uint32_t* b, uint32_t n) {
  double s=0, q=0;
  for (int i=0;i<32;++i) { s+=double(f32(a[i])); q+=double(f32(b[i])); }
  double m=s/n, v=std::max(0.0,q/n-m*m);
  uint32_t mf=bits(float(m)), vf=bits(float(v));
  bn_stats_bits::result r{};
  assert(bn_stats_bits::compute(a,b,n,r));
  if (r.mean_fp32!=mf || r.variance_fp32!=vf ||
      r.mean_bf16!=fp32_bf16_bits::narrow(mf) || r.variance_bf16!=fp32_bf16_bits::narrow(vf)) {
    std::fprintf(stderr,"n=%u got %08x %08x expected %08x %08x\n",n,r.mean_fp32,r.variance_fp32,mf,vf);
    std::abort();
  }
}
int main() {
  uint32_t a[32]={}, b[32]={};
  // Cancellation of heterogeneous magnitudes, including ordered rounding.
  a[0]=bits(0x1p100f); a[1]=bits(1.0f); a[2]=bits(-0x1p100f);
  a[3]=bits(0x1p-149f); a[4]=bits(-0x1p-148f);
  b[0]=bits(0x1p100f); check(a,b,3);
  // FP32 midpoint, ties-to-even and both neighboring tie directions.
  std::memset(a,0,sizeof a); std::memset(b,0,sizeof b);
  a[0]=bits(1.0f); a[1]=bits(0x1p-24f); check(a,b,1);
  a[0]=0x3f800001; check(a,b,1);
  // BF16 midpoint after binary64 -> FP32 rounding.
  a[0]=bits(1.0f); a[1]=bits(0x1p-8f); check(a,b,1);
  a[0]=bits(1.0f+0x1p-7f); check(a,b,1);
  std::mt19937 rng(73429);
  for (unsigned k=0;k<20000;++k) {
    // Coherent moments, including nearly constant data where subtraction is
    // cancellation-sensitive. Each core contributes one FP32 sample.
    for (int i=0;i<32;++i) {
      float x=float(int(rng()%2001)-1000) / 32.0f;
      if (k&1) x=1.0f + float(int(rng()%17)-8)*0x1p-12f;
      a[i]=bits(x); b[i]=bits(x*x);
    }
    check(a,b,32);
  }
  for (unsigned k=0;k<100000;++k) {
    for (int i=0;i<32;++i) {
      // Finite normals and subnormals, broad independent signed exponents.
      a[i]=rng(); b[i]=rng() & 0x7fffffff;
      if ((a[i]&0x7f800000)==0x7f800000) a[i]^=0x00800000;
      if ((b[i]&0x7f800000)==0x7f800000) b[i]^=0x00800000;
    }
    check(a,b,1+(rng()%(1u<<20)));
  }
  bn_stats_bits::result out{1,2,3,4};
  a[0]=0x7f800000; assert(!bn_stats_bits::compute(a,b,1,out));
  assert(out.mean_fp32==1 && out.variance_fp32==2 && out.mean_bf16==3 && out.variance_bf16==4);
  assert(!bn_stats_bits::compute(a,b,0,out));
  assert(!bn_stats_bits::compute(a,b,(1u<<20)+1,out));
  std::puts("bn_stats_bits contract passed");
}
