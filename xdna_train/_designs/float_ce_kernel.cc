// Keep the integer IEEE primitives shared across Float/BF16 and the original
// softmax/NLL modes; they otherwise inline many copies into the same image.
#define XDNA_FLOAT_LOSS_SHARED __attribute__((noinline))
#include "float_ce_frame.h"
#include "float_ce_nll_rows.h"
#include "float_ce_nll_sideband.h"
#if !defined(XDNA_CE_LOG) && !defined(XDNA_CE_NLL)
extern "C" void float_ce_frame_kernel(const uint8_t* __restrict input,uint8_t* __restrict output) {
  float_ce_frame::evaluate(reinterpret_cast<const uint32_t*>(input),reinterpret_cast<uint32_t*>(output));
}

#endif
#if !defined(XDNA_CE_LEGACY) && !defined(XDNA_CE_LOG)
extern "C" void float_ce_nll_reset(uint8_t* carry) {
  *reinterpret_cast<float_ce_nll_rows::State*>(carry)={};
}
#ifndef XDNA_CE_NLL_NO_FITTED
extern "C" void float_ce_nll_rows_step(const uint8_t* data,const uint8_t* labels,const uint8_t* params,
    uint8_t* output,uint8_t* carry,uint8_t* frame,uint32_t n,uint32_t classes,uint32_t rows,uint32_t flags,
    uint32_t ignore_lo,uint32_t ignore_hi) {
  auto* work=reinterpret_cast<uint32_t*>(frame);
  float_ce_nll_rows::visit(data,labels,params,output,*reinterpret_cast<float_ce_nll_rows::State*>(carry),
      n,classes,rows,flags,uint64_t(ignore_lo)|(uint64_t(ignore_hi)<<32),work,work+float_ce_frame::input_words);
}
#endif
#ifndef XDNA_CE_NLL_NO_INDEXED
extern "C" void float_ce_nll_index_finish(const uint8_t* input,uint8_t* output,uint8_t* carry,uint8_t* workspace,
    uint32_t rows,uint32_t total,uint32_t reduction) {
  using namespace float_ce_nll;
  auto* state=reinterpret_cast<float_ce_nll_rows::State*>(carry);
  (void)workspace;
  using namespace exact_float_bits;
  for(unsigned i=0;i<rows;++i,++state->row) {
    const auto& r=reinterpret_cast<const Record*>(input)[i];
    const bool valid=!(r.flags&(ignored|invalid));
    const auto weight=valid?r.weight:0u;
    const auto term=valid?multiply(r.logit^0x80000000u,weight):0u;
    state->status|=unsigned(bool(r.flags&invalid));
    if(!reduction)reinterpret_cast<uint32_t*>(output)[i]=term;
    else {
      state->loss=add(state->loss,term);
      state->weight=add(state->weight,weight);
      if(reduction==1 && state->row+1==total)state->loss=divide(state->loss,state->weight);
    }
  }
}
extern "C" void float_ce_nll_index_label(const uint8_t* labels,uint8_t* out,
    uint32_t index,uint32_t first,uint32_t classes,uint32_t ignore_lo,uint32_t ignore_hi) {
  using namespace float_ce_nll;
  const auto bits=uint64_t(ignore_lo)|(uint64_t(ignore_hi)<<32);
  int64_t ignore;
  __builtin_memcpy(&ignore,&bits,sizeof(ignore));
  reinterpret_cast<Record*>(out)[index]=make(first+index,reinterpret_cast<const int64_t*>(labels)[index],ignore,classes);
}
extern "C" void float_ce_nll_index_logit(const uint8_t* input,uint8_t* out,uint32_t row,uint32_t at) {
  using namespace float_ce_nll;
  auto& r=reinterpret_cast<Record*>(out)[row];
  if(!(r.flags&(ignored|invalid)))r.logit=reinterpret_cast<const uint32_t*>(input)[at];
}
extern "C" void float_ce_nll_index_sort(uint8_t* block,uint32_t n,uint32_t by_row) {
  using namespace float_ce_nll;
  auto* p=reinterpret_cast<Record*>(block);
  for(uint32_t i=1;i<n;++i) {
    const auto x=p[i];
    unsigned j=i;
    while(j && less_record(x,p[j-1],by_row!=0)) { p[j]=p[j-1]; --j; }
    p[j]=x;
  }
}
extern "C" void float_ce_nll_index_status(const uint8_t* input,uint8_t* carry,uint32_t rows) {
  using namespace float_ce_nll;
  const auto* r=reinterpret_cast<const Record*>(input);
  for(uint32_t i=0;i<rows;++i)carry[1]|=uint8_t(bool(r[i].flags&invalid));
}
extern "C" void float_ce_nll_index_error(uint8_t* output,const uint8_t* carry) {
  *reinterpret_cast<uint32_t*>(output)=carry[1];
}
extern "C" void float_ce_nll_index_scatter(const uint8_t* input,uint8_t* output,uint32_t rows,uint32_t classes,
    uint32_t first,uint32_t count,uint32_t reduction) {
  using namespace float_ce_nll;
  const auto* r=reinterpret_cast<const Record*>(input);
  const auto* grad=reinterpret_cast<const uint32_t*>(r+rows);
  auto* out=reinterpret_cast<uint32_t*>(output);
  for(uint32_t i=0;i<count;++i)out[i]=0;
  const auto last=first+count;
  for(uint32_t i=first/classes;i<rows && i*classes<last;++i) {
    if(r[i].flags&(ignored|invalid|padding))continue;
    const auto at=i*classes+uint32_t(r[i].label);
    if(at>=first && at<last)out[at-first]=backward_value(r[i],grad[reduction?0:i],reduction?grad[1]:0,reduction);
  }
}
extern "C" void float_ce_nll_index_merge(const uint8_t* lhs,const uint8_t* rhs,uint8_t* output,
    uint8_t* state,uint32_t li,uint32_t ri,uint32_t oi,uint32_t present,uint32_t by_row) {
  using namespace float_ce_nll;
  const auto* a=(present&1)?reinterpret_cast<const Record*>(lhs)+li:nullptr;
  const auto* b=(present&2)?reinterpret_cast<const Record*>(rhs)+ri:nullptr;
  const bool right=choose_right(a,b,by_row!=0);
  reinterpret_cast<Record*>(output)[oi]=right?*b:*a;
  state[0]=right;
}
extern "C" void float_ce_nll_index_weight(const uint8_t* input,const uint8_t* weights,uint8_t* output,
    uint32_t row,uint32_t base) {
  using namespace float_ce_nll;
  auto entry=reinterpret_cast<const Record*>(input)[row];
  if(!(entry.flags&(ignored|invalid|padding))) {
    entry.weight=reinterpret_cast<const uint32_t*>(weights)[uint32_t(entry.label)-base];
    entry.flags|=found;
  }
  reinterpret_cast<Record*>(output)[row]=entry;
}
#endif
extern "C" void float_ce_nll_end(const uint8_t* carry,uint8_t* output) {
  const auto* state=reinterpret_cast<const float_ce_nll_rows::State*>(carry);
  auto* status=reinterpret_cast<uint32_t*>(output);
  status[0]=state->loss;status[1]=state->weight;status[2]=state->status;
}

#endif
#if !defined(XDNA_CE_LEGACY) && !defined(XDNA_CE_NLL) && !defined(XDNA_CE_LOG_NO_SWEEPS)
// State stays in a private aligned arena slot; every row begins with a
// fresh integer-IEEE carry, seeded by the previous device sweep if needed.
extern "C" void float_ce_sweep_begin(uint8_t* state,const uint8_t* stats,uint32_t sweep) {
  using namespace float_ce_frame;
  auto* carry=reinterpret_cast<LogSoftmaxCarry*>(state);
  if(sweep && sweep!=3) *carry=restore_stats(*reinterpret_cast<const LogSoftmaxStats*>(stats));
  else *carry=LogSoftmaxCarry{};
}
extern "C" void float_ce_sweep_step(const uint8_t* input,uint8_t* state,uint8_t* output,
    uint32_t first,uint32_t count,uint32_t sweep,uint32_t bf16) {
  using namespace float_ce_frame;
  auto* carry=reinterpret_cast<LogSoftmaxCarry*>(state);
  if(sweep>=3) {
    using namespace float_loss_bits;
#if defined(__AIE_ARCH__)
    { alignas(64) uint32_t tmp[16], etmp[16];
      unsigned i=first, end=first+count;
      for(;i+16<=end;i+=16) {
        #pragma clang loop unroll(disable)
        for(unsigned j=0;j<16;++j)
          tmp[j]=bf16?uint32_t(reinterpret_cast<const uint16_t*>(input)[i+j])<<16:
                        reinterpret_cast<const uint32_t*>(input)[i+j];
        if(sweep==3) { for(unsigned j=0;j<16;++j)carry->total=add(carry->total,tmp[j]); }
        else {
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)reinterpret_cast<uint32_t*>(output)[i+j]=multiply(etmp[j],carry->maximum);
        }
      }
      if(i<end) {
        unsigned n=end-i;
        #pragma clang loop unroll(disable)
        for(unsigned j=0;j<16;++j)
          tmp[j]=j<n?(bf16?uint32_t(reinterpret_cast<const uint16_t*>(input)[i+j])<<16:reinterpret_cast<const uint32_t*>(input)[i+j]):0xff800000u;
        if(sweep==3) { for(unsigned j=0;j<n;++j)carry->total=add(carry->total,tmp[j]); }
        else {
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<n;++j)reinterpret_cast<uint32_t*>(output)[i+j]=multiply(etmp[j],carry->maximum);
        }
      }
    }
    return;
#else
    for(unsigned i=first;i<first+count;++i) {
      const auto x=bf16?uint32_t(reinterpret_cast<const uint16_t*>(input)[i])<<16:
                         reinterpret_cast<const uint32_t*>(input)[i];
      if(sweep==3)carry->total=add(carry->total,x);
      else reinterpret_cast<uint32_t*>(output)[i]=multiply(exp_nonpositive(x),carry->maximum);
    }
    return;
#endif
  }
  apply_row_op(log_softmax_ops[sweep],*carry,count,[&](unsigned i) {
    i+=first;
    return bf16?uint32_t(reinterpret_cast<const uint16_t*>(input)[i])<<16:
                reinterpret_cast<const uint32_t*>(input)[i];
  },[&](unsigned i,uint32_t value) {
    i+=first;
    if(bf16)reinterpret_cast<uint16_t*>(output)[i]=fp32_bf16_bits::narrow(value);
    else reinterpret_cast<uint32_t*>(output)[i]=value;
  });
}
extern "C" void float_ce_sweep_finish(uint8_t* state,uint8_t* stats,uint32_t sweep,uint32_t bf16) {
  using namespace float_ce_frame;
  auto* carry=reinterpret_cast<LogSoftmaxCarry*>(state);
  if(sweep==1)carry->finish(bf16);
  if(sweep==3)carry->maximum=bf16?round_bf(carry->total):carry->total;
  *reinterpret_cast<LogSoftmaxStats*>(stats)=row_stats(*carry);
}

extern "C" void float_ce_sweep_subtract(const uint8_t* grad,const uint8_t* scaled,uint8_t* output,
    uint32_t count,uint32_t bf16) {
  const auto* term=reinterpret_cast<const uint32_t*>(scaled);
  for(uint32_t i=0;i<count;++i) {
    if(bf16)reinterpret_cast<uint16_t*>(output)[i]=fp32_bf16_bits::narrow(float_loss_bits::sub(
        uint32_t(reinterpret_cast<const uint16_t*>(grad)[i])<<16,term[i]));
    else reinterpret_cast<uint32_t*>(output)[i]=float_loss_bits::sub(reinterpret_cast<const uint32_t*>(grad)[i],term[i]);
  }
}

#endif

// Independent feeds: max consumes the first read, sum-exp and normalize
// traverse the cached second read. Neither intermediates nor headers visit DDR.
#if !defined(XDNA_CE_LEGACY) && !defined(XDNA_CE_NLL) && !defined(XDNA_CE_LOG_NO_ROWS)
extern "C" void float_ce_log_rows(const uint8_t* first,const uint8_t* second,uint8_t* output,
    uint32_t rows,uint32_t classes,uint32_t format,uint32_t backward) {
  using namespace float_ce_frame;
  const auto bf16=format&1, raster_channels=format>>1;
  const auto spatial=raster_channels?classes/raster_channels:1;
  for(uint32_t r=0;r<rows;++r) {
    const auto offset=r*classes;
    const auto load=[&](const uint8_t* src,unsigned i) {
      // Iterate in logical NCHW order even though DMA delivered NHWC.
      const auto physical=raster_channels?(i%spatial)*raster_channels+i/spatial:i;
      return bf16?uint32_t(reinterpret_cast<const uint16_t*>(src)[offset+physical])<<16:
                  reinterpret_cast<const uint32_t*>(src)[offset+i];
    };
    const auto store=[&](unsigned i,uint32_t value) {
      if(bf16)reinterpret_cast<uint16_t*>(output)[offset+i]=fp32_bf16_bits::narrow(value);
      else reinterpret_cast<uint32_t*>(output)[offset+i]=value;
    };
    if(backward) {
      using namespace float_loss_bits;
      uint32_t total=0;
      for(unsigned i=0;i<classes;++i)total=add(total,load(first,i));
      if(bf16)total=round_bf(total);
#if defined(__AIE_ARCH__)
      { alignas(64) uint32_t tmp[16], etmp[16], ptmp[16];
        unsigned i=0;
        for(;i+16<=classes;i+=16) {
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)tmp[j]=load(second,i+j);
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)store(i+j,float_loss_bits::sub(load(first,i+j),float_loss_bits::multiply(etmp[j],total)));
        }
        if(i<classes) {
          unsigned n=classes-i;
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<16;++j)tmp[j]=j<n?load(second,i+j):0xff800000u;
          vector_float_bits::exp_nonpositive16(tmp,etmp);
          #pragma clang loop unroll(disable)
          for(unsigned j=0;j<n;++j)store(i+j,float_loss_bits::sub(load(first,i+j),float_loss_bits::multiply(etmp[j],total)));
        }
      }
#else
      for(unsigned i=0;i<classes;++i)
        store(i,sub(load(first,i),multiply(exp_nonpositive(load(second,i)),total)));
#endif
    } else {
      LogSoftmaxCarry carry;
      for(const auto op:log_softmax_ops) {
        if(op==RowOp::Normalize)carry.finish(bf16);
        apply_row_op(op,carry,classes,[&](unsigned i){return load(op==RowOp::Max?first:second,i);},store);
      }
    }
  }
}
#endif
