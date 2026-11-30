#pragma once
#include "float_loss_bits.h"
#if defined(__AIE_ARCH__)
#include "vector_exp_bits.h"
#endif

// One row per private frame. Float arrays x/y/weight start at words 64,
// 192 and 320. Header: mode, classes, reduction, reserved, upstream,
// carried loss, carried weight, flags (first=1,last=2,weighted=4), signed
// int64 target (8:9), signed int64 ignore index (10:11), prior error (12),
// and total weight bits (13). Output words 0..127 are the vector or per-row
// loss; 128/129/130 are reduction loss, total weight and invalid-label flag.
// Reductions carry FP32 device results, never BF16 or host partials.
namespace float_ce_frame {
constexpr unsigned values=128,input_words=1024,output_words=256;
enum Mode:uint32_t { log_softmax=0, log_softmax_backward=1, nll_forward=2, nll_backward=3 };
enum Reduction:uint32_t { none=0,mean=1,sum=2 };
inline uint64_t wide(const uint32_t* x){return uint64_t(x[0])|(uint64_t(x[1])<<32);}
inline bool greater(uint32_t a,uint32_t b) {
  const uint32_t x=(a&0x80000000u)?~a:(a^0x80000000u);
  const uint32_t y=(b&0x80000000u)?~b:(b^0x80000000u);
  return x>y;
}
inline uint32_t round_bf(uint32_t x) {return uint32_t(fp32_bf16_bits::narrow(x))<<16;}

// These handlers are shared by private frames and streamed row passes. Never
// replace the second pass with an online log-sum-exp: the per-term FP32
// subtraction and addition order would then differ from log_softmax.
struct LogSoftmaxCarry {
  uint32_t maximum=0,total=0,logarithm=0;
  bool have_max=false;
  void max_term(uint32_t x) {
    using namespace float_loss_bits;
    if(!have_max){maximum=x;have_max=true;}
    else if((x&0x7fffffffu)>inf || (maximum&0x7fffffffu)>inf)maximum=nan;
    else if(greater(x,maximum))maximum=x;
  }
  void exp_term(uint32_t x) {
    using namespace float_loss_bits;
    total=add(total,exp_nonpositive(sub(x,maximum)));
  }
  void finish(bool bf16) {
    using namespace float_loss_bits;
    logarithm=log_positive(bf16?round_bf(total):total);
    if(bf16)logarithm=round_bf(logarithm);
  }
  uint32_t normalize(uint32_t x)const {
    using namespace float_loss_bits;
    return sub(sub(x,maximum),logarithm);
  }
};

// Two device words per row are sufficient across the oversized sweeps.
// In phase 2, read the max and replace the entire pair, so normalize can
// receive both values over one independent DMA route in phase 3.
struct LogSoftmaxStats {uint32_t maximum,logarithm;};
inline LogSoftmaxStats row_stats(const LogSoftmaxCarry& carry) {
  return {carry.maximum,carry.logarithm};
}
inline LogSoftmaxCarry restore_stats(LogSoftmaxStats stats) {
  LogSoftmaxCarry carry;
  carry.maximum=stats.maximum;carry.have_max=true;carry.logarithm=stats.logarithm;
  return carry;
}

// Header opcode meanings are independent of where the payload is stored.
// A counted loop in the rows engine can feed any contiguous slice to an op;
// keep the same carry across slices, including tails of long rows.
enum class RowOp : uint8_t { Max, SumExp, Normalize };
inline constexpr RowOp log_softmax_ops[]={RowOp::Max,RowOp::SumExp,RowOp::Normalize};
template<class Load,class Store>
inline void apply_row_op(RowOp op, LogSoftmaxCarry& carry, unsigned count, Load load, Store store) {
  switch(op) {
    case RowOp::Max:
      for(unsigned i=0;i<count;++i)carry.max_term(load(i));
      break;
    case RowOp::SumExp:
#if defined(__AIE_ARCH__)
      // Vectorize the per-element exp; the total still accumulates one
      // exact addition per element in row order, like the scalar loop.
      // Tails use the padded vector form so no scalar exp call remains.
      { alignas(64) uint32_t tmp[16], etmp[16];
        unsigned i=0;
        for(;i+16<=count;i+=16) {
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)tmp[j]=float_loss_bits::sub(load(i+j),carry.maximum);
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)carry.total=float_loss_bits::add(carry.total,etmp[j]);
        }
        if(i<count) {
          unsigned n=count-i;
          for(unsigned j=0;j<16;++j)
            tmp[j]=j<n?float_loss_bits::sub(load(i+j),carry.maximum):0xff800000u;
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<n;++j)carry.total=float_loss_bits::add(carry.total,etmp[j]);
        }
      }
      break;
#else
      for(unsigned i=0;i<count;++i)carry.exp_term(load(i));
      break;
#endif
    case RowOp::Normalize:
      for(unsigned i=0;i<count;++i)store(i,carry.normalize(load(i)));
      break;
  }
}

template<bool NllOnly=false>
inline void evaluate(const uint32_t* in,uint32_t* out) {
  using namespace float_loss_bits;
  const auto mode=in[0],count=in[1],reduction=in[2],flags=in[7];
  const bool bf16=flags&8;
  const auto load=[&](unsigned offset,unsigned index) {
    if(!bf16)return in[offset+index];
    if(offset==64 && (flags&16))index=(index%in[15])*in[14]+index/in[15];
    return uint32_t(reinterpret_cast<const uint16_t*>(in+offset)[index])<<16;
  };
  const auto store=[&](unsigned index,uint32_t value) {
    if(bf16)reinterpret_cast<uint16_t*>(out)[index]=fp32_bf16_bits::narrow(value);
    else out[index]=value;
  };
  if(!count || count>values || mode>nll_backward || reduction>sum)return;
  if constexpr (!NllOnly) {
  if(mode==log_softmax) {
    LogSoftmaxCarry carry;
    for(auto op:log_softmax_ops) {
      if(op==RowOp::Normalize)carry.finish(bf16);
      apply_row_op(op,carry,count,[&](unsigned i){return load(64,i);},store);
    }
    return;
  }
  if(mode==log_softmax_backward) {
    uint32_t total=0;
    for(unsigned i=0;i<count;++i)total=add(total,load(64,i));
    if(bf16)total=round_bf(total);
#if defined(__AIE_ARCH__)
    // Vectorize the per-element exp and scale; the final subtraction and
    // store stay scalar-exact per element, matching the scalar order.
    { alignas(64) uint32_t tmp[16], etmp[16];
      unsigned i=0;
      for(;i+16<=count;i+=16) {
        #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)tmp[j]=load(192,i+j);
        vector_float_bits::exp_nonpositive16(tmp,etmp);
        #pragma clang loop unroll(disable)
        for(unsigned j=0;j<16;++j)store(i+j,sub(load(64,i+j),multiply(etmp[j],total)));
      }
      if(i<count) {
        unsigned n=count-i;
        #pragma clang loop unroll(disable)
        for(unsigned j=0;j<16;++j)tmp[j]=j<n?load(192,i+j):0xff800000u;
        vector_float_bits::exp_nonpositive16(tmp,etmp);
        #pragma clang loop unroll(disable)
        for(unsigned j=0;j<n;++j)store(i+j,sub(load(64,i+j),multiply(etmp[j],total)));
      }
    }
    return;
#else
    for(unsigned i=0;i<count;++i)store(i,sub(load(64,i),multiply(exp_nonpositive(load(192,i)),total)));
    return;
#endif
  }
  }
  const auto label=wide(in+8),ignore=wide(in+10);
  const bool ignored=label==ignore,invalid=!ignored && label>=uint64_t(count);
  const uint32_t weight=ignored || invalid?0:((flags&4)?load(320,unsigned(label)):one);
  if(mode==nll_forward && bf16) {
    // Pinned ATen CPU NLL uses eight BF16 cascade accumulators, with
    // narrowing after every subtraction/addition, and an exact valid count.
    uint32_t partial[8];for(unsigned i=0;i<8;++i)partial[i]=(flags&1)?0:in[16+i];
    uint32_t ignored_count=(flags&1)?0:in[24];
    if(ignored)++ignored_count;
    if(!ignored && !invalid) {
      partial[0]=round_bf(sub(partial[0],load(64,unsigned(label))));
      unsigned power=4;unsigned ceil_log=0;for(uint32_t v=in[15]-1;v;v>>=1)++ceil_log;
      if(ceil_log/8>power)power=ceil_log/8;
      const uint32_t mask=(uint32_t(1)<<power)-1;
      for(unsigned j=0;j<7;++j) {
        if(uint64_t(in[14]) & (uint64_t(mask)<<(j*power)))break;
        partial[j+1]=round_bf(add(partial[j+1],partial[j]));partial[j]=0;
      }
    }
    for(unsigned i=0;i<8;++i)out[136+i]=partial[i];
    out[144]=ignored_count;out[130]=((flags&1)?0:in[12])|uint32_t(invalid);
    uint32_t total=0;for(unsigned i=0;i<8;++i)total=round_bf(add(total,partial[i]));
    const uint32_t weight_total=round_bf(detail::integer(in[15]-ignored_count));
    if((flags&2) && reduction==mean)total=round_bf(divide(total,weight_total));
    out[128]=uint32_t(fp32_bf16_bits::narrow(total));
    out[129]=uint32_t(fp32_bf16_bits::narrow(weight_total));
    return;
  }
  if(mode==nll_forward) {
    const uint32_t loss=ignored || invalid?0:multiply(load(64,unsigned(label))^0x80000000u,weight);
    if(reduction==none)out[0]=loss;
    uint32_t carried=(flags&1)?0:in[5],weights=(flags&1)?0:in[6];
    if(reduction!=none){carried=add(carried,loss);weights=add(weights,weight);}
    if((flags&2) && reduction==mean)carried=divide(carried,weights);
    out[128]=carried;out[129]=weights;out[130]=((flags&1)?0:in[12])|uint32_t(invalid);
    return;
  }
  for(unsigned i=0;i<count;++i)store(i,0);
  if(!ignored && !invalid) {
    const uint32_t upstream=bf16?(in[4]&0xffffu)<<16:in[4];
    const uint32_t total_weight=bf16?(in[13]&0xffffu)<<16:in[13];
    uint32_t gradient=reduction==mean?divide(upstream,total_weight):upstream;
    if(bf16 && reduction==mean)gradient=round_bf(gradient);
    store(unsigned(label),multiply(gradient^0x80000000u,weight));
  }
  out[130]=((flags&1)?0:in[12])|uint32_t(invalid);
}
} // namespace float_ce_frame
