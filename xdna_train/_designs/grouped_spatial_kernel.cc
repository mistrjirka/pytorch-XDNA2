#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

namespace {
using bf = bfloat16;
using Vec = aie::vector<float,16>;

inline Vec widen(aie::vector<bf,16> v) {
  aie::accum<accfloat,16> a;
  a.from_vector(v);
  return a.to_vector<float>();
}
inline aie::vector<bf,16> narrow(Vec v) {
  aie::accum<accfloat,16> a;
  a.from_vector(v);
  return a.to_vector<bf>();
}
inline bool in_bounds(int y,int x,int H,int W) {
  return unsigned(y)<unsigned(H) && unsigned(x)<unsigned(W);
}
struct Geometry {
  int ih,iw,oh,ow,s;
  bool reverse;
  Geometry(int ih,int iw,int oh,int ow,int s,int reverse):ih(ih),iw(iw),oh(oh),ow(ow),s(s),reverse(reverse) {}
  int src_h() const { return reverse?oh:ih; }
  int src_w() const { return reverse?ow:iw; }
  int dst_h() const { return reverse?ih:oh; }
  int dst_w() const { return reverse?iw:ow; }
  int sample(int y,int x,int dy,int dx) const {
    if (!in_bounds(y,x,dst_h(),dst_w())) return -1;
    if (reverse) {
      y-=dy;x-=dx;
      if (s==2 && ((y|x)&1)) return -1;
      if (s==2) {y>>=1;x>>=1;}
    } else {y=y*s+dy;x=x*s+dx;}
    if (!in_bounds(y,x,src_h(),src_w())) return -1;
    return (y+1)*(src_w()+2)+x+1;
  }
};
}

#ifdef DEPTHWISE_WINDOW
extern "C" void depthwise_window_bf16(const bf* x,const bf* w,bf* y,int ih,int iw,int oh,int ow,int s,int reverse,int first,int count) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  Geometry g(ih,iw,oh,ow,s,reverse);
  alignas(32) bf wt[9][16];
  for(int t=0;t<9;++t) for(int lane=0;lane<16;++lane) wt[t][lane]=w[lane*9+t];
  for(int row=0;row<count;++row) for(int col=0;col<g.dst_w()+2;++col) {
    auto acc=aie::zeros<float,16>();
    const int yy=first+row-1,xx=col-1;
    for(int ty=0;ty<3;++ty) for(int tx=0;tx<3;++tx) {
      const int at=g.sample(yy,xx,ty-1,tx-1);
      if(at<0)continue;
      acc=aie::add(acc,aie::mul(widen(aie::load_v<16>(x+at*16)),
                              widen(aie::load_v<16>(wt[3*ty+tx]))).to_vector<float>());
    }
    aie::store_v(y+(row*(g.dst_w()+2)+col)*16,narrow(acc));
  }
  aie::set_rounding(saved);
}
#endif

#ifdef DEPTHWISE_DW
extern "C" void depthwise_partial_bf16(const bf* x,const bf* dy,float* partial,int ih,int iw,int oh,int ow,int s,int reverse,int first,int count) {
  Geometry g(ih,iw,oh,ow,s,reverse);
  alignas(64) float sums[9][16]{};
  const int wp=g.iw+2;
  for(int row=0;row<count;++row) for(int col=0;col<g.ow;++col) {
    const auto d=widen(aie::load_v<16>(dy+(row*g.ow+col)*16));
    const int y=(first+row)*g.s,xp=col*g.s;
    const auto* line=x+(row*g.s*wp+xp)*16;
    for(int ty=0;ty<3;++ty) for(int tx=0;tx<3;++tx) {
      if(!in_bounds(y+ty-1,xp+tx-1,g.ih,g.iw))continue;
      auto* out=sums[3*ty+tx];
      const auto a=widen(aie::load_v<16>(line+(ty*wp+tx)*16));
      aie::store_v(out,aie::add(aie::load_v<16>(out),aie::mul(a,d).to_vector<float>()));
    }
  }
  for(int t=0;t<9;++t) aie::store_v(partial+16*t,aie::load_v<16>(sums[t]));
}
#endif

#if defined(GROUPED_WINDOW) || defined(GROUPED_DW)
namespace {
inline aie::block_vector<bfp16ebs8,64> quant(const bf* v) {
  aie::accum<accfloat,64> a;
  a.from_vector(aie::load_v<64>(v));
  return aie::block_vector<bfp16ebs8,64>(::to_v64bfp16ebs8(a));
}
}
#endif

#ifdef GROUPED_WINDOW
extern "C" void grouped_window_bfp(const bf* x,const bf* w,bf* y,int ih,int iw,int oh,int ow,int s,int reverse,int first,int count) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  Geometry g(ih,iw,oh,ow,s,reverse);
  const int pitch=g.dst_w()+2, pixels=count*pitch;
  alignas(64) bf wt[9][64], panel[64];
  for(int t=0;t<9;++t)
    for(int o=0;o<8;++o) for(int i=0;i<8;++i)
      wt[t][o*8+i]=g.reverse?w[(i*8+o)*9+t]:w[(o*8+i)*9+t];
  int yy=first-1,xx=-1;
  for(int p=0;p<pixels;p+=8) {
    alignas(32) int sy[8],sx[8];
    uint64_t valid=0;
    for(int lane=0;lane<8;++lane) {
      sy[lane]=yy;sx[lane]=xx;
      if(p+lane<pixels && in_bounds(yy,xx,g.dst_h(),g.dst_w()))valid|=uint64_t(255)<<(8*lane);
      if (++xx==g.dst_w()+1) {xx=-1;++yy;}
    }
    auto sum=aie::zeros<bf,64>();
    for(int t=0;t<9;++t) {
      for(int lane=0;lane<8;++lane) {
        const int at=(valid>>(8*lane))&1 ? g.sample(sy[lane],sx[lane],t/3-1,t%3-1) : -1;
        aie::store_v(panel+8*lane,at>=0?aie::load_v<8>(x+8*at):aie::zeros<bf,8>());
      }
      aie::accum<accfloat,64> carry(sum);
      carry=mac_8x8_8x8T(quant(panel),quant(wt[t]),carry);
      sum=carry.to_vector<bf>();
    }
    auto mask=aie::mask<64>::from_uint32(uint32_t(valid),uint32_t(valid>>32));
    aie::store_v(y+8*p,aie::select(aie::zeros<bf,64>(),sum,mask));
  }
  aie::set_rounding(saved);
}
#endif

#ifdef GROUPED_DW
extern "C" void grouped_dw_bfp(const bf* x,const bf* d,bf* result,int ih,int iw,int oh,int ow,int s,int reverse,int first,int count) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  Geometry g(ih,iw,oh,ow,s,reverse);
  const int xp=g.iw+2,dp=g.ow+2;
  alignas(64) bf a[64],b[64],out[64];
  for(int t=0;t<9;++t) {
    aie::accum<accfloat,64> acc(aie::zeros<float,64>());
    int y=0,col=0;
    for(int p=0;p<g.oh*g.ow;p+=8) {
      for(int lane=0;lane<8;++lane) {
        const int iy=y*g.s+t/3-1,ix=col*g.s+t%3-1;
        const bool valid=p+lane<g.oh*g.ow;
        aie::store_v(a+lane*8,valid && in_bounds(iy,ix,g.ih,g.iw)?
            aie::load_v<8>(x+((iy+1)*xp+ix+1)*8):aie::zeros<bf,8>());
        const auto* dy=valid?d+((y+1)*dp+col+1)*2:d;
        b[lane*8]=valid?dy[0]:bf(0.f);b[lane*8+1]=valid?dy[1]:bf(0.f);
        for(int i=2;i<8;++i)b[lane*8+i]=bf(0.f);
        if (++col==g.ow) {col=0;++y;}
      }
      aie::store_v(a,aie::transpose(aie::load_v<64>(a),8,8));
      aie::store_v(b,aie::transpose(aie::load_v<64>(b),8,8));
      acc=mac_8x8_8x8T(quant(b),quant(a),acc);
    }
    aie::store_v(out,acc.to_vector<bf>());
    for(int o=0;o<2;++o) for(int i=0;i<8;++i)result[(o*8+i)*9+t]=out[o*8+i];
  }
  aie::set_rounding(saved);
}
#endif
