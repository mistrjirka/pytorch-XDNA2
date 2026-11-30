#pragma once
#include "float_loss_bits.h"
#include "fp32_bf16_bits.h"
#include "gradient_norm_bits.h"
#include "vector_sum_bits.h"

namespace loss_reduce_bits {
enum Mode : uint32_t { fp32_sum=1, fp32_mean=2, norm=3, norm_singleton=4, bf16_mean=5,
                       fp32_map=6, fp32_backward_mean=7, fp32_backward_sum=8,
                       bf16_backward=9, fp32_derivative=10, fp32_multiply=11 };
constexpr unsigned lanes=32;
inline uint32_t round_bf(uint32_t value) {return uint32_t(fp32_bf16_bits::narrow(value))<<16;}
inline uint32_t square_difference(uint32_t a,uint32_t b,bool bf16) {
  using namespace float_loss_bits;
  auto diff=sub(a,b);
  if(bf16)diff=round_bf(diff);
  const auto square=multiply(diff,diff);
  return bf16?round_bf(square):square;
}
inline void begin(uint32_t* state) {for(unsigned lane=0;lane<lanes;++lane)state[lane]=0;}
// Counter/base-256 carry reproduces each old level's left-to-right FP32
// fold, including its short final group, with no DDR partials.
inline void norm_push(uint32_t* state,unsigned level,uint32_t value) {
  do {
    value=gradient_norm_bits::add_positive(state[2*level],value);
    if(++state[2*level+1]!=256) {state[2*level]=value;return;}
    state[2*level]=state[2*level+1]=0;
  } while(++level<4);
}
inline uint32_t norm_finish(uint32_t* state) {
  for(unsigned level=0;level<4;++level) {
    if(!state[2*level+1])continue;
    bool higher=false;
    for(unsigned j=level+1;j<4;++j)higher|=state[2*j+1]!=0;
    if(!higher)return state[2*level];
    norm_push(state,level+1,state[2*level]);
  }
  return 0;
}
// Reproduce the previous 128-way FP32 fold tree in the same logical
// order, without writing intermediate levels to DDR.
inline void stats_push(uint32_t* carry,unsigned level,uint32_t x) {
  for (;level<4;++level) {
    x=float_loss_bits::add(carry[2*level],x);
    if (++carry[2*level+1]!=128) {carry[2*level]=x;return;}
    carry[2*level]=carry[2*level+1]=0;
  }
}
inline void stats_step(const uint32_t* input,uint32_t* carry,unsigned mode) {
  const unsigned planes=mode>>18, width=(mode&(1<<16))?64:128;
  const bool last=++carry[8]==planes;
  const unsigned live=last?(mode>>8)&255:width;
  if(last)carry[8]=0;
  for(unsigned c=0;c<live;++c)
    stats_push(carry,0,input[((c%32)/4)*16+(c/32)*4+c%4]);
}
inline uint32_t stats_finish(uint32_t* carry,unsigned mode,unsigned divisor) {
  for(unsigned level=0;level<4;++level) {
    if(!carry[2*level+1])continue;
    bool higher=false;
    for(unsigned j=level+1;j<4;++j)higher|=carry[2*j+1]!=0;
    if(!higher) {
      const auto sum=carry[2*level];
      return mode&(1<<17)?fp32_bf16_bits::narrow(float_loss_bits::divide_integer(sum,divisor)):sum;
    }
    stats_push(carry,level+1,carry[2*level]);
  }
  return 0;
}
inline void update(const void* a,const void* b,uint32_t* state,unsigned count,Mode mode) {
  using namespace float_loss_bits;
  if(mode==norm_singleton) {
    state[0]=uint32_t(static_cast<const uint16_t*>(a)[0]&0x7fffu)<<16;
    return;
  }
  if(mode==fp32_sum) {
    // FP32 MSE: element i adds to lane i % 16 (vector_sum_bits order);
    // finish folds the lanes. Every full frame is a multiple of 16.
    const auto* x=static_cast<const uint32_t*>(a);
    const auto* y=static_cast<const uint32_t*>(b);
    unsigned i=0;
#if defined(__AIE_ARCH__)
    constexpr unsigned step=vector_sum_bits::lanes;
    using vector_sum_bits::vf;
    vf acc=aie::load_v<step>(reinterpret_cast<const float*>(state));
    for(;i+step<=count;i+=step) {
      const vf d=aie::sub(aie::load_v<step>(reinterpret_cast<const float*>(x+i)),
                          aie::load_v<step>(reinterpret_cast<const float*>(y+i)));
      acc=aie::add(acc,vector_sum_bits::mulf(d,d));
    }
    aie::store_v(reinterpret_cast<float*>(state),acc);
#endif
    for(;i<count;++i) {
      auto& lane=state[i&(vector_sum_bits::lanes-1)];
      lane=add(lane,square_difference(x[i],y[i],false));
    }
    return;
  }
  for(unsigned i=0;i<count;++i) {
    uint32_t value;
    if(mode==norm) {
      auto x=uint32_t(static_cast<const uint16_t*>(a)[i])<<16;
      value=multiply(x,x);
    } else if(mode==bf16_mean) {
      value=square_difference(uint32_t(static_cast<const uint16_t*>(a)[i])<<16,
                              uint32_t(static_cast<const uint16_t*>(b)[i])<<16,true);
    } else value=square_difference(static_cast<const uint32_t*>(a)[i],static_cast<const uint32_t*>(b)[i],false);
    // Retain Float MSE's sequential FP32 carry. Norm's positive lanes
    // retain subnormals and avoid the single-accumulator 2^24-lane plateau.
    auto& lane=state[mode==norm ? i%lanes : 0];
    lane=mode==norm?gradient_norm_bits::add_positive(lane,value):add(lane,value);
  }
}
inline void update_rows(const uint16_t* a,const uint16_t* b,uint32_t* state,unsigned pixels,unsigned channels) {
  const unsigned pitch=(channels+1)&~1u;
  auto sum=state[0];
  for(unsigned p=0;p<pixels;++p)
    for(unsigned c=0;c<channels;++c)
      sum=float_loss_bits::add(sum,square_difference(uint32_t(a[p*pitch+c])<<16,
                                                    uint32_t(b[c*pixels+p])<<16,true));
  state[0]=sum;
}
// Shared bit model for the device's bounded second stage. The caller
// supplies one FP32 partial per worker in increasing (column,row) order.
inline uint32_t sum_partials(const uint32_t* partials, unsigned workers) {
  uint32_t sum=0;
  for(unsigned i=0;i<workers;++i)sum=exact_float_bits::add(sum,partials[i]);
  return sum;
}
inline void finish(uint32_t* state,Mode mode,uint32_t count) {
  if(mode==norm) {
    uint32_t sum=0;
    for(unsigned lane=0;lane<lanes;++lane)sum=gradient_norm_bits::add_positive(sum,state[lane]);
    state[0]=sum;
  } else if(mode==fp32_sum) {
    state[0]=vector_sum_bits::fold(state);
  } else if(mode==fp32_mean || mode==bf16_mean) {
    if(mode==fp32_mean)state[0]=vector_sum_bits::fold(state);
    state[0]=float_loss_bits::divide_integer(state[0],count);
    if(mode==bf16_mean)state[0]=fp32_bf16_bits::narrow(state[0]);
  }
}
inline uint32_t combine_partials(const uint32_t* partials,unsigned workers,Mode mode,uint32_t count) {
  uint32_t state[vector_sum_bits::lanes]={sum_partials(partials,workers)};
  finish(state,mode,count);
  return state[0];
}
} // namespace loss_reduce_bits
