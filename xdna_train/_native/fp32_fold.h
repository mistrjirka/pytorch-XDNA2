#pragma once
#include "row_copy.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Device FP32 reductions through float_loss frames (float_loss_frame.h). A
// frame task has 1024 input words: header words 0..7, FP32 values from word
// 64. Its result is output word 0 of the same task's 4096-byte output frame.
// Every level joins only FP32 partials. The last frame alone divides by the
// exact integer count and rounds to BF16 once, when requested.
namespace fp32_fold {
constexpr size_t values=128,window=16,frame=4096,value_offset=64*4;
constexpr uint32_t widen_mode=0,fold_mode=6;
template<class Buffer> struct Read {Buffer source;row_copy::Plan plan;};
template<class Buffer> struct Stage {
  size_t tasks;
  std::vector<uint32_t> controls;
  std::vector<Read<Buffer>> reads;
  Buffer destination;
  row_copy::Plan write;
  Stage(size_t n,Buffer dest,size_t bytes):tasks(n),controls(n*frame/4,0),destination(dest),write{n*frame,bytes,{}}{}
  std::string key()const{return "n"+std::to_string(tasks);}
  std::string args()const{return "--tasks "+std::to_string(tasks);}
  uint32_t* header(size_t task){return controls.data()+task*frame/4;}
};
// The final frame's division and BF16 rounding. A Float result keeps the raw
// FP32 sum (divisor 1); a BF16 sum divides by 1, which is exact.
struct Finish {
  uint32_t divisor;
  bool narrow;
};
inline void check(const Finish& finish) {
  if(!finish.divisor || finish.divisor>(uint32_t(1)<<24) || (!finish.narrow && finish.divisor!=1))
    throw std::invalid_argument("FP32 fold needs an exact positive divisor and a BF16 result for division");
}
inline void fold_header(uint32_t* header,size_t amount,const Finish& finish,bool final) {
  header[0]=fold_mode;header[1]=uint32_t(amount);header[2]=1;header[3]=finish.divisor;
  header[7]=uint32_t(final && finish.narrow);
}
// Bytes of the first partial level when more than one frame is needed.
inline size_t partial_bytes(size_t count) {return ((count+values-1)/values)*4;}
// Reduces count FP32 values at the start of from. Intermediate levels
// alternate between to and from (the values are consumed level by level), so
// to needs partial_bytes(count) and from holds count values.
template<class Buffer>
void reduce(std::vector<Stage<Buffer>>& stages,size_t count,const Finish& finish,Buffer from,Buffer to,Buffer result) {
  check(finish);
  if(!count || count>(size_t(1)<<26))throw std::invalid_argument("FP32 fold count outside bounded frames");
  size_t remaining=count;
  do {
    const size_t next=(remaining+values-1)/values;
    for(size_t first=0;first<next;first+=window) {
      const size_t n=std::min(window,next-first);const bool final=next==1;
      Stage<Buffer> stage(n,final?result:to,final?4:next*4);
      row_copy::Plan read{remaining*4,n*frame,{}};
      for(size_t j=0;j<n;++j) {
        const size_t index=(first+j)*values,amount=std::min(values,remaining-index);
        fold_header(stage.header(j),amount,finish,final);
        read.add(index*4,j*frame+value_offset,amount*4,1,amount*4,amount*4);
        stage.write.add(j*frame,(first+j)*4,4,1,4,4);
      }
      stage.reads.push_back({from,std::move(read)});stages.push_back(std::move(stage));
    }
    remaining=next;std::swap(from,to);
  } while(remaining>1);
}
} // namespace fp32_fold
