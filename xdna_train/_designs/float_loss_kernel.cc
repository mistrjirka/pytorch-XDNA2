#define XDNA_FLOAT_FRAME_FAMILY 0
#include "float_loss_frame.h"
#include "vector_sum_bits.h"
#if !defined(XDNA_FLOAT_TRANSPORT_ONLY) && !defined(XDNA_FLOAT_MEAN_ONLY)
#include "loss_reduce_bits.h"
#ifndef XDNA_REDUCE_SELECT
#define XDNA_REDUCE_BF16
#define XDNA_REDUCE_BLOCKED
#define XDNA_REDUCE_EDGE
#define XDNA_REDUCE_FLOAT
#define XDNA_REDUCE_MAP
#define XDNA_REDUCE_BF16_MAP
#define XDNA_REDUCE_BLOCKED_MAP
#define XDNA_REDUCE_NORM
#define XDNA_REDUCE_STATS
#define XDNA_REDUCE_RELU
#endif
#ifdef XDNA_REDUCE_RELU
#include "bf16_sigmoid_bits.h"
#endif
#ifdef XDNA_NORM_VECTOR
#include "gradient_norm_leaf.h"
#endif
#include "halfword_bits.h"
// Odd panels store a fixed n+1 halfword envelope per channel. If plane
// stride is odd, the shim sends even-indexed channels before odd ones.
static uint16_t planar_lane(const uint16_t* y,unsigned p,unsigned ch,unsigned n,unsigned channels,
                            unsigned frame,unsigned per_batch,unsigned flags) {
  if(!per_batch)return y[ch*n+p];
  const unsigned odd_plane=flags&1;
  const unsigned batch=frame/per_batch;
  const unsigned origin=frame+odd_plane*(batch*(channels-1)+ch);
  const unsigned order=odd_plane?ch/2+(ch&1)*((channels+1)/2):ch;
  return halfword_bits::read(y,order*(n+1)+halfword_bits::lane(origin)+p);
}
static unsigned blocked_lanes(unsigned channels,unsigned ordinal,unsigned area,unsigned& first,unsigned& pixel,unsigned& batch) {
  const unsigned blocks=(channels+127)/128, pairs=(area+1)/2;
  first=128*(ordinal%blocks);
  pixel=2*(ordinal/blocks%pairs);
  batch=ordinal/blocks/pairs;
  return channels-first<128?channels-first:128;
}
static uint32_t blocked_planar(const uint16_t* y,unsigned p,unsigned c,unsigned n,unsigned area,
                              unsigned origin) {
  const unsigned order=(area&1)?c/2+(c&1)*((n+1)/2):c;
  return uint32_t(y[p*256+2*order+((origin+p+c*area)&1)])<<16;
}
#ifndef XDNA_REDUCE_NO_SUM
extern "C" void loss_reduce_begin(uint8_t* output) {
  loss_reduce_bits::begin(reinterpret_cast<uint32_t*>(output));
}
extern "C" void loss_reduce_step(const uint8_t* a,const uint8_t* b,uint8_t* output,uint32_t n,uint32_t mode,
                                  uint32_t ordinal,uint32_t per_batch,uint32_t odd_plane) {
  auto* carry=reinterpret_cast<uint32_t*>(output);
#if defined(XDNA_REDUCE_FLOAT) || defined(XDNA_REDUCE_BF16)
  if(odd_plane&128) {
    carry[0]=loss_reduce_bits::sum_partials(reinterpret_cast<const uint32_t*>(a),n);
    return;
  }
#endif
#ifdef XDNA_NORM_VECTOR
  if(mode==loss_reduce_bits::norm) {
    const auto* input=reinterpret_cast<const uint16_t*>(a);
    for(unsigned first=0;first<n;first+=256) {
      const auto remaining=n-first;
      loss_reduce_bits::norm_push(carry,0,gradient_norm_bits::vector_leaf(input+first,remaining<256?remaining:256));
    }
    return;
  }
#endif
#ifdef XDNA_REDUCE_STATS
  if((mode&255)==14) {loss_reduce_bits::stats_step(reinterpret_cast<const uint32_t*>(a),carry,mode);return;}
#endif
#ifdef XDNA_REDUCE_BF16
  if(mode>>8 && (per_batch || (odd_plane&2))) {
    const auto* x=reinterpret_cast<const uint16_t*>(a);
    const auto* y=reinterpret_cast<const uint16_t*>(b);
    const unsigned channels=mode>>8,pitch=(channels+1)&~1u;
    using namespace exact_float_bits;
    for(unsigned p=0;p<n;++p)for(unsigned c=0;c<channels;++c) {
      const auto u=uint32_t(x[p*pitch+c])<<16;
      const auto v=uint32_t(planar_lane(y,p,c,n,channels,ordinal,per_batch,odd_plane))<<16;
      carry[0]=add(carry[0],(odd_plane&2)?loss_reduce_bits::square_difference(v,u,true):
                                           loss_reduce_bits::square_difference(u,v,true));
    }
    return;
  }
  if(mode>>8) {loss_reduce_bits::update_rows(reinterpret_cast<const uint16_t*>(a),reinterpret_cast<const uint16_t*>(b),carry,n,mode>>8);return;}
  if(mode==5) {loss_reduce_bits::update(a,b,carry,n,loss_reduce_bits::bf16_mean);return;}
#endif
#ifdef XDNA_REDUCE_NORM
  if(mode==4) {loss_reduce_bits::update(a,b,carry,n,loss_reduce_bits::norm_singleton);return;}
#ifndef XDNA_NORM_VECTOR
  if(mode==3) {loss_reduce_bits::update(a,b,carry,n,loss_reduce_bits::norm);return;}
#endif
#endif
#ifdef XDNA_REDUCE_FLOAT
  loss_reduce_bits::update(a,b,carry,n,loss_reduce_bits::fp32_sum);
#endif
}
#ifdef XDNA_REDUCE_BLOCKED
extern "C" void loss_reduce_blocked(const uint8_t* a,const uint8_t* b,uint8_t* state,uint8_t* deferred,
                                     uint32_t channels,uint32_t ordinal,uint32_t area,uint32_t flags) {
  using namespace float_loss_bits;
  unsigned first,p,batch;
  const unsigned n=blocked_lanes(channels,ordinal,area,first,p,batch);
  const unsigned origin=(batch*channels+first)*area+p;
  const auto* x=reinterpret_cast<const uint16_t*>(a);
  const auto* y=reinterpret_cast<const uint16_t*>(b);
  auto& sum=*reinterpret_cast<uint32_t*>(state);
  auto* pending=reinterpret_cast<uint16_t*>(deferred);
  const auto sq=[&](unsigned row,unsigned c) {
    const auto u=uint32_t(x[row*128+c])<<16,v=blocked_planar(y,row,c,n,area,origin);
    return (flags&2)?loss_reduce_bits::square_difference(v,u,true):loss_reduce_bits::square_difference(u,v,true);
  };
  for(unsigned c=0;c<n;++c)sum=add(sum,sq(0,c));
  if(p+1==area)return;
  // Preserve the global pixel-major reduction order across channel blocks.
  for(unsigned c=0;c<n;++c)pending[first+c]=uint16_t(sq(1,c)>>16);
  if(first+n==channels)for(unsigned c=0;c<channels;++c)sum=add(sum,uint32_t(pending[c])<<16);
}
#endif
#endif
#if defined(XDNA_REDUCE_CAST) || !defined(XDNA_REDUCE_SELECT)
extern "C" void loss_cast_frame(const uint8_t* a,uint8_t* out,uint32_t n,uint32_t mode) {
  const auto kind=mode&255;
  if(kind==18) {
    const auto* x=reinterpret_cast<const uint16_t*>(a);
    auto* z=reinterpret_cast<uint32_t*>(out);
    unsigned i=0;
#if defined(__AIE_ARCH__)
    for(;i+16<=n;i+=16) {
      const auto v=aie::load_v<16>(reinterpret_cast<const int16_t*>(x+i));
      const auto [lo,hi]=aie::interleave_zip(aie::zeros<int16_t,16>(),v,1);
      aie::store_v(reinterpret_cast<int16_t*>(z+i),aie::concat(lo,hi));
    }
#endif
    for(;i<n;++i)z[i]=uint32_t(x[i])<<16;
    return;
  }
  if(kind==20 || kind==21) {
    const unsigned channels=mode>>8, lanes=(channels+1)&~1u;
    if(kind==20) {
      const auto* x=reinterpret_cast<const uint16_t*>(a);
      auto* z=reinterpret_cast<uint32_t*>(out);
      for(unsigned c=0;c<channels;++c)for(unsigned p=0;p<n;++p)
        z[c*n+p]=uint32_t(x[p*lanes+c])<<16;
    } else {
      const auto* x=reinterpret_cast<const uint32_t*>(a);
      auto* z=reinterpret_cast<uint16_t*>(out);
      for(unsigned p=0;p<n;++p)for(unsigned c=0;c<lanes;++c)
        z[p*lanes+c]=c<channels?fp32_bf16_bits::narrow(x[c*n+p]):uint16_t(0);
    }
    return;
  }
  if(kind==19) {
    const auto* x=reinterpret_cast<const uint32_t*>(a);
    auto* z=reinterpret_cast<uint16_t*>(out);
    unsigned i=0;
#if defined(__AIE_ARCH__)
    for(;i+16<=n;i+=16) {
      const auto v=aie::load_v<16>(reinterpret_cast<const int32_t*>(x+i));
      const auto odd=aie::gt(aie::bit_and(0x10000,v),0);
      const auto bias=aie::select(aie::broadcast<int32_t,16>(0x7fff),aie::broadcast<int32_t,16>(0x8000),odd);
      const auto rounded=aie::add(v,bias);
      const auto nan=aie::gt(aie::bit_and(0x7fffffff,v),0x7f800000);
      const auto bits=aie::select(rounded,aie::broadcast<int32_t,16>(0x7fc00000),nan);
      aie::store_v(reinterpret_cast<int16_t*>(z+i),aie::filter_odd(aie::vector_cast<int16_t>(bits)));
    }
#endif
    for(;i<n;++i)z[i]=fp32_bf16_bits::narrow(x[i]);
    if(n&1)z[n]=0;
  }
}
#endif

#ifndef XDNA_REDUCE_NO_MAP
extern "C" void loss_map_frame(const uint8_t* a,const uint8_t* b,uint8_t* out,const uint8_t* saved,
                                uint32_t n,uint32_t mode,uint32_t count,
                                uint32_t ordinal,uint32_t per_batch,uint32_t odd_plane) {
  using namespace float_loss_bits;
  const auto kind=mode&255;
#if defined(XDNA_REDUCE_CAST) || !defined(XDNA_REDUCE_SELECT)
  if(kind>=18 && kind<=21) {loss_cast_frame(a,out,n,mode);return;}
#endif
#ifdef XDNA_REDUCE_RELU
  if(kind==17) {
    const auto* src=reinterpret_cast<const uint16_t*>(a);
    auto* dst=reinterpret_cast<uint16_t*>(out);
    for(unsigned i=0;i<n;i+=4) {
      for(unsigned lane=0;lane<3;++lane)dst[i+lane]=bf16_sigmoid_bits::sigmoid(src[i+lane]);
      dst[i+3]=src[i+3];
    }
    return;
  }
#endif
#ifdef XDNA_REDUCE_RELU
  if(kind==16) {
    const auto* src=reinterpret_cast<const uint16_t*>(a);
    auto* dst=reinterpret_cast<uint16_t*>(out);
    for(unsigned i=0;i<n;++i) {
      const unsigned word=src[i];
      dst[i]=(word>0x8000u && word<=0xff80u)?0:word;
    }
    if(n&1)dst[n]=0;
    return;
  }
#endif
#if defined(XDNA_REDUCE_BF16_MAP) || defined(XDNA_REDUCE_BLOCKED_MAP) || defined(XDNA_REDUCE_EDGE)
  if(kind==9) {
    const auto* x=reinterpret_cast<const uint16_t*>(a);
    const auto* y=reinterpret_cast<const uint16_t*>(b);
    auto* z=reinterpret_cast<uint16_t*>(out);
    const unsigned c=mode>>8,pitch=(c+1)&~1u;
    const auto seed=uint32_t(*reinterpret_cast<const uint16_t*>(saved+3072))<<16;
    const auto norm=loss_reduce_bits::round_bf(divide_integer(bits(2.f),count));
    if(odd_plane&32) {
      // A whole raster word belongs to this worker. One or two physical
      // rows, with each planar lane in a word-aligned envelope.
      const unsigned row_count=(odd_plane&64)?2:1;
      const unsigned envelope=(n+2)&~1u;
      for(unsigned r=0;r<row_count;++r) {
        const auto* yr=y+2*r*envelope;
        const unsigned skip=(ordinal+r*per_batch)&1;
        for(unsigned p=0;p<n;++p)for(unsigned j=0;j<2;++j) {
          const unsigned at=2*(r*n+p)+j;
          if(j>=c) {z[at]=0;continue;}
          const auto u=uint32_t(x[at])<<16;
          const auto v=uint32_t(yr[j*envelope+p+(skip^(j*(odd_plane&1)))])<<16;
          const auto diff=loss_reduce_bits::round_bf((odd_plane&2)?sub(v,u):sub(u,v));
          z[at]=fp32_bf16_bits::narrow(multiply(loss_reduce_bits::round_bf(multiply(norm,diff)),seed));
        }
      }
      return;
    }
#ifdef XDNA_REDUCE_BLOCKED_MAP
    if(odd_plane&16) {
      unsigned first,p,batch;
      const unsigned live=blocked_lanes(c,ordinal,per_batch,first,p,batch);
      const unsigned origin=(batch*c+first)*per_batch+p;
      for(unsigned row=0;row<2;++row)for(unsigned j=0;j<128;++j) {
        const unsigned at=row*128+j;
        if(j>=live || p+row>=per_batch) {z[at]=0;continue;}
        const auto u=uint32_t(x[at])<<16,v=blocked_planar(y,row,j,live,per_batch,origin);
        const auto diff=loss_reduce_bits::round_bf((odd_plane&2)?sub(v,u):sub(u,v));
        z[at]=fp32_bf16_bits::narrow(multiply(loss_reduce_bits::round_bf(multiply(norm,diff)),seed));
      }
      return;
    }
#endif
#ifdef XDNA_REDUCE_EDGE
    if(odd_plane&8) {
      const unsigned area=per_batch, step=area<256?2*area:512;
      const unsigned first=ordinal*step;
      for(unsigned i=0;i<n;++i) {
        const unsigned channel=((first+i)/area)%c;
        const auto u=uint32_t(x[2*i+(channel&1)])<<16;
        const auto v=uint32_t(y[i])<<16;
        const auto diff=loss_reduce_bits::round_bf((odd_plane&2)?sub(v,u):sub(u,v));
        z[i]=fp32_bf16_bits::narrow(multiply(loss_reduce_bits::round_bf(multiply(norm,diff)),seed));
      }
      if(n&1)z[n]=0;
      return;
    }
#endif
#ifdef XDNA_REDUCE_BF16_MAP
    for(unsigned p=0;p<n;++p)for(unsigned j=0;j<pitch;++j) {
      if(j>=c) {if(!(odd_plane&4))z[p*pitch+j]=0;continue;}
      const auto u=uint32_t(x[p*pitch+j])<<16;
      const auto v=uint32_t(planar_lane(y,p,j,n,c,ordinal,per_batch,odd_plane))<<16;
      const auto diff=loss_reduce_bits::round_bf((odd_plane&2)?sub(v,u):sub(u,v));
      z[(odd_plane&4)?j*n+p:p*pitch+j]=fp32_bf16_bits::narrow(multiply(loss_reduce_bits::round_bf(multiply(norm,diff)),seed));
    }
#endif
    return;
  }
#endif
#ifdef XDNA_REDUCE_MAP
  const auto* x=reinterpret_cast<const uint32_t*>(a);
  const auto* y=reinterpret_cast<const uint32_t*>(b);
  auto* z=reinterpret_cast<uint32_t*>(out);
  const uint32_t scale=kind==7?divide_integer(bits(2.f),count):bits(2.f);
  const uint32_t seed=(kind==7||kind==8)?*reinterpret_cast<const uint32_t*>(saved+3072):bits(1.f);
  unsigned i=0;
#if defined(__AIE_ARCH__)
  // Per-element FP32 maps on 16 lanes. The vector multiply is AIE2P's
  // emulated FP32 multiply (as in adam_kernel.cc); the scalar tail and the
  // bitwise kinds 12/13 keep the exact soft-float path.
  if(kind!=12 && kind!=13) {
    using vector_sum_bits::vf;
    using vector_sum_bits::mulf;
    constexpr unsigned step=vector_sum_bits::lanes;
    const vf vscale=vector_sum_bits::bcast(scale),vseed=vector_sum_bits::bcast(seed);
    const auto* xf=reinterpret_cast<const float*>(x);
    const auto* yf=reinterpret_cast<const float*>(y);
    auto* zf=reinterpret_cast<float*>(z);
    for(;i+step<=n;i+=step) {
      const vf u=aie::load_v<step>(xf+i),v=aie::load_v<step>(yf+i);
      vf r;
      if(kind==6) {const vf d=aie::sub(u,v);r=mulf(d,d);}
      else if(kind==11)r=mulf(u,v);
      else if(kind==15)r=aie::sub(u,v);
      else if(kind==10)r=mulf(vscale,aie::sub(u,v));
      else r=mulf(mulf(vscale,aie::sub(u,v)),vseed);
      aie::store_v(zf+i,r);
    }
  }
#endif
  for(;i<n;++i) {
    if(kind==6)z[i]=loss_reduce_bits::square_difference(x[i],y[i],false);
    else if(kind==11)z[i]=multiply(x[i],y[i]);
    else if(kind==12)z[i]=x[i]&0x7fffffffu;
    else if(kind==13) {
      const auto magnitude=x[i]&0x7fffffffu;
      z[i]=(!magnitude || magnitude>inf)?0:(one|(x[i]&0x80000000u));
    }
    else if(kind==15)z[i]=sub(x[i],y[i]);
    else if(kind==10)z[i]=multiply(scale,sub(x[i],y[i]));
    else z[i]=multiply(multiply(scale,sub(x[i],y[i])),seed);
  }
#endif
}
#endif
#ifndef XDNA_REDUCE_NO_SUM
extern "C" void loss_reduce_finish(uint8_t* output,uint32_t mode,uint32_t n) {
  auto* carry=reinterpret_cast<uint32_t*>(output);
#ifdef XDNA_REDUCE_STATS
  if((mode&255)==14) {carry[0]=loss_reduce_bits::stats_finish(carry,mode,n);return;}
#endif
#ifdef XDNA_REDUCE_NORM
  if(mode==loss_reduce_bits::norm) {carry[0]=loss_reduce_bits::norm_finish(carry);return;}
#endif
#if defined(XDNA_REDUCE_BF16) || defined(XDNA_REDUCE_BLOCKED)
  if((mode&255)==5) {loss_reduce_bits::finish(carry,loss_reduce_bits::bf16_mean,n);return;}
#endif
#ifdef XDNA_REDUCE_FLOAT
  if(mode==1)loss_reduce_bits::finish(carry,loss_reduce_bits::fp32_sum,n);
  if(mode==2)loss_reduce_bits::finish(carry,loss_reduce_bits::fp32_mean,n);
#endif
}
#endif
#endif // XDNA_FLOAT_TRANSPORT_ONLY
#if !defined(XDNA_FLOAT_REDUCE_ONLY) && !defined(XDNA_FLOAT_MEAN_ONLY)
#ifndef XDNA_FLOAT_NO_FRAME
extern "C" void float_loss_frame_kernel(const uint8_t* __restrict input,uint8_t* __restrict output) {
  float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(input),reinterpret_cast<uint32_t*>(output));
}
#endif
#ifndef XDNA_FLOAT_NO_ROWS
#if !defined(XDNA_FLOAT_SELECT_ROWS) || defined(XDNA_FLOAT_ADD)
extern "C" void bf16_add_stream_frame(const uint8_t* lhs,const uint8_t* rhs,uint8_t* output,uint32_t count) {
  const auto* x=reinterpret_cast<const uint16_t*>(lhs);
  const auto* y=reinterpret_cast<const uint16_t*>(rhs);
  auto* z=reinterpret_cast<uint16_t*>(output);
  for(uint32_t j=0;j<count;++j)
    z[j]=fp32_bf16_bits::narrow(float_loss_bits::add(uint32_t(x[j])<<16,uint32_t(y[j])<<16));
  if(count&1)z[count]=0;
}
#endif
#if !defined(XDNA_FLOAT_SELECT_ROWS) || defined(XDNA_FLOAT_THRESHOLD)
extern "C" void bf16_threshold_backward_stream_frame(const uint8_t* grad,const uint8_t* saved,
                                                        uint8_t* output,uint32_t count) {
  const auto* g=reinterpret_cast<const uint16_t*>(grad);
  const auto* s=reinterpret_cast<const uint16_t*>(saved);
  auto* z=reinterpret_cast<uint16_t*>(output);
  for(uint32_t j=0;j<count;++j) {
    const uint32_t word=s[j];
    // Torch: self <= 0 ? +0 : grad. Select all positive encodings and
    // negative NaNs, but neither sign of zero nor negative infinity.
    const bool pass=(word-1u<0x7fffu)|(word>0xff80u);
    z[j]=pass?g[j]:0;
  }
  if(count&1)z[count]=0;
}
#endif
#if !defined(XDNA_FLOAT_SELECT_ROWS) || defined(XDNA_FLOAT_LEGACY_WIDEN)
extern "C" void bf16_adam_widen_stream_frame(const uint8_t* input,uint8_t* output) {
  const auto* src=reinterpret_cast<const uint16_t*>(input);
  auto* dst=reinterpret_cast<uint32_t*>(output);
  for(unsigned i=0;i<256;++i)dst[i]=uint32_t(src[i])<<16;
}
#endif
#if !defined(XDNA_FLOAT_SELECT_ROWS) || defined(XDNA_FLOAT_BIAS)
extern "C" void bf16_column_sum_begin(uint8_t* output,uint32_t lanes) {
  auto* sum=reinterpret_cast<uint32_t*>(output);
  for(uint32_t c=0;c<lanes;++c)sum[c]=0;
}
extern "C" void bf16_column_sum_step(const uint8_t* input,uint8_t* output,uint32_t lanes,
    uint32_t rows,uint32_t start,uint32_t pitch,uint32_t height,uint32_t width) {
  const auto* dy=reinterpret_cast<const uint16_t*>(input);
  auto* sum=reinterpret_cast<uint32_t*>(output);
  // The ordered raster can start mid-row or mid-image. Reuse the first
  // quotient for the remainder instead of emitting both div and mod calls.
  uint32_t x=0,y=0;
  const uint32_t period=height+2;
  if(pitch) {
    const uint32_t row=start/pitch;
    x=start-row*pitch;
    y=row-(row/period)*period;
  }
#if defined(__AIE_ARCH__)
  if(lanes==2) {
    // One word feeds two channel owners. Only the first two lanes of each
    // vector contribute. The 128-row shard stays well within the 4 KiB
    // input slot even when the final vector load reads its padding.
    auto carry=aie::zeros<float,vector_sum_bits::lanes>();
    carry.set(__builtin_bit_cast(float,sum[0]),0);
    carry.set(__builtin_bit_cast(float,sum[1]),1);
    for(uint32_t r=0;r<rows;++r,dy+=2) {
      if(!pitch || (x<width && y<height)) {
        aie::accum<accfloat,vector_sum_bits::lanes> v;
        v.from_vector(aie::load_unaligned_v<vector_sum_bits::lanes>(reinterpret_cast<const bfloat16*>(dy)));
        carry=aie::add(carry,v.template to_vector<float>());
      }
      if(pitch && ++x==pitch) {x=0;if(++y==period)y=0;}
    }
    sum[0]=float_loss_bits::bits(carry.get(0));
    sum[1]=float_loss_bits::bits(carry.get(1));
    return;
  }
#endif
  for(uint32_t r=0;r<rows;++r,dy+=lanes) {
    if(!pitch || (x<width && y<height)) {
      // Each channel still adds its rows in order; only the lanes are
      // vectorized, so the result is bit-identical (normal inputs).
      uint32_t c=0;
#if defined(__AIE_ARCH__)
      constexpr uint32_t step=vector_sum_bits::lanes;
      auto* f=reinterpret_cast<float*>(sum);
      for(;c+step<=lanes;c+=step)
        aie::store_v(f+c,aie::add(aie::load_v<step>(f+c),vector_sum_bits::widen(dy+c)));
#endif
      for(;c<lanes;++c)
        sum[c]=float_loss_bits::add(sum[c],uint32_t(dy[c])<<16);
    }
    if(pitch && ++x==pitch) {x=0;if(++y==period)y=0;}
  }
}
extern "C" void bf16_column_sum_nchw_step(const uint8_t* input,uint8_t* output,uint32_t count,
    uint32_t start,uint32_t skip,uint32_t spatial,uint32_t active) {
  const auto* dy=reinterpret_cast<const uint16_t*>(input);
  auto* sum=reinterpret_cast<uint32_t*>(output);
  // Element i is plane offset j = start + i - skip: j < 0 is skipped, the
  // first spatial values feed sum[0] and, when active == 2, the next
  // spatial values feed sum[1]. Each frame range adds as one 16-lane sum.
  const auto clamp=[count](int64_t v,uint32_t low) {
    return uint32_t(v<int64_t(low)?low:(v>int64_t(count)?count:v));
  };
  const int64_t origin=int64_t(skip)-int64_t(start);
  const uint32_t lo=clamp(origin,0),mid=clamp(origin+spatial,lo);
  if(mid>lo)sum[0]=float_loss_bits::add(sum[0],vector_sum_bits::sum_bf16(dy,lo,mid));
  if(active==2) {
    const uint32_t hi=clamp(origin+2*int64_t(spatial),mid);
    if(hi>mid)sum[1]=float_loss_bits::add(sum[1],vector_sum_bits::sum_bf16(dy,mid,hi));
  }
}
extern "C" void bf16_column_sum_nchw_combine(const uint8_t* input,uint8_t* output,uint32_t frames) {
  const auto* partials=reinterpret_cast<const uint32_t*>(input);
  auto* sum=reinterpret_cast<uint32_t*>(output);
  // The worker writes one FP32 pair per original frame. Fold in its global
  // ordinal, across DMA chunks without resetting the carry. Grouping by
  // worker would discard low terms under cancellation.
  uint32_t a=sum[0],b=sum[1];
  for(uint32_t i=0;i<frames;++i,partials+=2) {
    a=float_loss_bits::add(a,partials[0]);
    b=float_loss_bits::add(b,partials[1]);
  }
  sum[0]=a;
  sum[1]=b;
}
extern "C" void bf16_column_sum_drain(const uint8_t* carry,uint8_t* output,uint32_t lanes) {
  const auto* sum=reinterpret_cast<const uint32_t*>(carry);
  auto* bf=reinterpret_cast<uint16_t*>(output);
  for(uint32_t c=0;c<lanes;++c)bf[c]=fp32_bf16_bits::narrow(sum[c]);
  if(lanes&1)bf[lanes]=0;
}
extern "C" void bf16_column_sum_finish(uint8_t* output,uint32_t lanes) {
  bf16_column_sum_drain(output,output,lanes);
}
#endif
#endif
#endif
#if !defined(XDNA_FLOAT_REDUCE_ONLY) && !defined(XDNA_FLOAT_TRANSPORT_ONLY)
extern "C" void float_mean_stream_begin(uint8_t* output) {
  *reinterpret_cast<uint32_t*>(output)=0;
}
extern "C" void float_mean_stream_accumulate(const uint8_t* input,uint8_t* output,
    uint32_t count,uint32_t divisor) {
  auto* carry=reinterpret_cast<uint32_t*>(output);
  const auto* values=reinterpret_cast<const uint32_t*>(input);
  uint32_t sum=*carry;
  if(count)sum=float_loss_bits::add(sum,vector_sum_bits::sum_f32(values,count));
  *carry=divisor?float_loss_bits::divide_integer(sum,divisor):sum;
}
#endif
