#pragma once
#include "float_loss_bits.h"

namespace float_ce_nll {
// Device record: keep the original row id and the validated signed int64
// target. Never route an ignored/invalid target through a weight lookup.
struct Record {
  int64_t label;
  uint32_t row, logit, weight, flags;
};
static_assert(sizeof(Record)==24);
enum : uint32_t { ignored=1,invalid=2,found=4,padding=8 };
inline bool less_record(const Record& lhs,const Record& rhs,bool by_row) {
  if(by_row)return lhs.row<rhs.row;
  const auto valid=[](const Record& r){return !(r.flags&(ignored|invalid|padding));};
  const bool a=valid(lhs),b=valid(rhs);
  if(a!=b)return a;
  if(a && lhs.label!=rhs.label)return lhs.label<rhs.label;
  return lhs.row<rhs.row;
}
// A streaming merge keeps at most one head record from each input. It must
// NOT pop the losing input: the two DMA lanes make independent progress.
inline bool choose_right(const Record* lhs,const Record* rhs,bool by_row) {
  return rhs && (!lhs || less_record(*rhs,*lhs,by_row));
}
struct MergeProgress {uint32_t left=0,right=0,output=0;};
// A block ending does not imply its run ended. To be correct at skewed
// boundaries, stop before choosing from the other head until the depleted
// input is refilled. The caller can keep the losing slot locked throughout.
inline MergeProgress merge_block(const Record* left,uint32_t nl,bool last_left,
                                 const Record* right,uint32_t nr,bool last_right,
                                 Record* output,uint32_t capacity,bool by_row) {
  MergeProgress p;
  while(p.output<capacity) {
    if((p.left==nl && !last_left) || (p.right==nr && !last_right))break;
    const Record* a=p.left<nl?left+p.left:nullptr;
    const Record* b=p.right<nr?right+p.right:nullptr;
    if(!a && !b)break;
    if(choose_right(a,b,by_row))output[p.output++]=right[p.right++];
    else output[p.output++]=left[p.left++];
  }
  return p;
}
// Monotone weight cursor. Keep the matched weight live for repeated targets.
// Advancing weights reads exactly one sequential record at a time; ignored,
// invalid and padding records never cause an advance.
struct WeightCursor {
  uint32_t index=0, bits=0;
  bool loaded=false;
  template<class Next> void visit(Record& row,Next read_next) {
    if(row.flags&(ignored|invalid|padding))return;
    const uint32_t label=uint32_t(row.label);
    if(!loaded) {bits=read_next();loaded=true;}
    while(index<label) {bits=read_next();++index;}
    row.weight=bits;row.flags|=found;
  }
};
inline Record make(uint32_t row,int64_t target,int64_t ignore,uint32_t classes) {
  const uint32_t flags=target==ignore?ignored:uint64_t(target)>=classes?invalid:0u;
  return {target,row,0,flags?0u:float_loss_bits::one,flags};
}
// A logical row can cross multiple payload slots. Capture only the target
// lane, after the original signed ignore comparison and range validation.
inline void capture(Record& row,const uint32_t* logits,uint32_t base,uint32_t count) {
  if(row.flags&(ignored|invalid|padding))return;
  const auto label=uint64_t(row.label);
  if(label>=base && label-base<count)row.logit=logits[label-base];
}
inline void join(Record& row,const uint32_t* weights,uint32_t base,uint32_t count) {
  if(row.flags&(ignored|invalid))return;
  const auto label=uint64_t(row.label);
  if(label>=base && label-base<count) {
    row.weight=weights[label-base];
    row.flags|=found;
  }
}
struct FloatCarry {
  uint32_t loss=0, total=0, error=0;
  uint32_t visit(const Record& row,uint32_t reduction) {
    using namespace float_loss_bits;
    error|=uint32_t(bool(row.flags&invalid));
    if(row.flags&(ignored|invalid))return 0;
    const uint32_t term=multiply(row.logit^0x80000000u,row.weight);
    if(reduction) {
      loss=add(loss,term);
      total=add(total,row.weight);
    }
    return term;
  }
  uint32_t finish(uint32_t reduction)const {
    return reduction==1?float_loss_bits::divide(loss,total):loss;
  }
};
inline uint32_t backward_value(const Record& row,uint32_t grad,uint32_t total,uint32_t reduction) {
  using namespace float_loss_bits;
  if(row.flags&(ignored|invalid|padding))return 0;
  const auto scaled=reduction==1?divide(grad,total):grad;
  return multiply(scaled^0x80000000u,row.weight);
}
}  // namespace float_ce_nll
