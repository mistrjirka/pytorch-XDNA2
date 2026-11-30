#pragma once
#include <stdint.h>
#include <stddef.h>
#include "float_ce_frame.h"

namespace float_ce_nll_rows {
// Private core carry. The old frame arithmetic is called with a one-class
// row because NLL uses only the selected class. Keep its BF16 cascade and
// exact row ordinal unchanged; the original target is checked first.
struct State {uint32_t row, status, loss, weight, partial[8], ignored;};
inline void visit(const uint8_t* data,const uint8_t* labels,const uint8_t* params,
                  uint8_t* output,State& state,uint32_t rows,uint32_t classes,
                  uint32_t total_rows,uint32_t flags,uint64_t ignore,uint32_t* frame,uint32_t* result) {
  using namespace float_ce_frame;
  const bool bf16=flags&8, weighted=flags&4, back=flags&16;
  const unsigned reduction=flags&3, elem=bf16?2:4;
  const auto* settings=reinterpret_cast<const uint32_t*>(params);
  for(uint32_t r=0;r<rows;++r,++state.row) {
    const auto* label_words=reinterpret_cast<const uint32_t*>(labels)+2*r;
    const uint64_t target=wide(label_words);
    const bool ignored=target==ignore, invalid=!ignored && target>=classes;
    for(unsigned i=0;i<25;++i)frame[i]=0;
    result[128]=result[129]=result[130]=result[144]=0;
    for(unsigned i=0;i<8;++i)result[136+i]=0;
    frame[0]=back?nll_backward:nll_forward;frame[1]=1;frame[2]=reduction;
    frame[7]=uint32_t(state.row==0) | (uint32_t(state.row+1==total_rows)<<1) | (flags&12);
    // A private sentinel for ignore, an out-of-range class for invalid, and
    // compact class zero for validated targets. Never index invalid targets.
    frame[8]=ignored?2:invalid?1:0;frame[10]=2;
    frame[5]=state.loss;frame[6]=state.weight;frame[12]=state.status;
    frame[14]=state.row;frame[15]=total_rows;frame[24]=state.ignored;
    for(unsigned i=0;i<8;++i)frame[16+i]=state.partial[i];
    if(back) {
      frame[4]=reduction?settings[0]:reinterpret_cast<const uint32_t*>(data)[r];
      frame[13]=settings[1];
    } else if(!ignored && !invalid) {
      const size_t at=size_t(r)*classes+target;
      if(bf16)reinterpret_cast<uint16_t*>(frame+64)[0]=reinterpret_cast<const uint16_t*>(data)[at];
      else frame[64]=reinterpret_cast<const uint32_t*>(data)[at];
    }
    if(weighted && !ignored && !invalid)frame[320]=settings[2+target];
    evaluate<true>(frame,result);
    state.loss=result[128];state.weight=result[129];state.status=result[130];state.ignored=result[144];
    for(unsigned i=0;i<8;++i)state.partial[i]=result[136+i];
    if(back) {
      auto* dst=output+size_t(r)*classes*elem;
      for(unsigned i=0;i<classes*elem;++i)dst[i]=0;
      if(!ignored && !invalid) {
        if(bf16)reinterpret_cast<uint16_t*>(dst)[target]=uint16_t(result[0]);
        else reinterpret_cast<uint32_t*>(dst)[target]=result[0];
      }
    } else if(!reduction)reinterpret_cast<uint32_t*>(output)[r]=result[0];
  }
}
} // namespace float_ce_nll_rows
