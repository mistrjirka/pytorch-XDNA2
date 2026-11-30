#pragma once
#include "fp32_fold.h"
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

// One map frame handles at most 128 pixels and four BF16 channels. Sixteen
// independent frames share each compute dispatch. Reduction levels join only
// FP32 partials; the last level alone writes the original BF16 scalar result.
namespace bf16_mse_plan {
constexpr size_t pixels=128,window=fp32_fold::window,frame=fp32_fold::frame;
struct Operation {
  std::array<int64_t,4> shape;
  bool backward;
  std::optional<size_t> literal_gradient_producer;
};
enum class Buffer {Rows,Target,Seed,Partial0,Partial1,Result};
using Read=fp32_fold::Read<Buffer>;
using Stage=fp32_fold::Stage<Buffer>;
struct Plan {std::vector<Stage> stages;size_t partial0=0,partial1=0;};
inline Plan make(const Operation& op,const window_inputs::RowStorage& source,
                 const std::optional<window_inputs::RowStorage>& output) {
  using adam_layout::layout_product;
  const auto& s=op.shape;
  if(s[0]<=0 || s[1]<=0 || s[1]>4 || s[2]<=0 || s[3]<=0 || (s[3]&1))
    throw std::invalid_argument("BF16 MSE requires whole aligned NCHW C1-4 rows");
  const int64_t spatial=layout_product(s[2],s[3]);
  const int64_t count=layout_product(layout_product(s[0],s[1]),spatial);
  if(count<=0 || count>(1<<24))throw std::invalid_argument("BF16 MSE count exceeds exact FP32 denominator");
  const size_t per_row=(size_t(s[3])+pixels-1)/pixels;
  const size_t tasks=size_t(layout_product(layout_product(s[0],s[2]),int64_t(per_row)));
  if(!tasks || tasks>4096)throw std::invalid_argument("BF16 MSE tile count exceeds bounded plan");
  if(op.backward && !output)throw std::invalid_argument("BF16 MSE gradient has no row declaration");
  const size_t target_bytes=size_t(count)*2,lanes=(size_t(s[1])+1)&~size_t(1);
  Plan result;result.partial0=tasks*4;result.partial1=((tasks+pixels-1)/pixels)*4;
  const size_t destination_bytes=op.backward?output->bytes:result.partial0;
  for(size_t first=0;first<tasks;first+=window) {
    const size_t n=std::min(window,tasks-first);
    Stage stage(n,op.backward?Buffer::Result:Buffer::Partial0,destination_bytes);
    row_copy::Plan x{source.bytes,n*frame,{}},y{target_bytes,n*frame,{}},seed{4,n*frame,{}};
    for(size_t j=0;j<n;++j) {
      const size_t ordinal=first+j,block=ordinal%per_row;
      const int64_t row=int64_t(ordinal/per_row),b=row/s[2],h=row%s[2],w=int64_t(block*pixels);
      const size_t amount=std::min(pixels,size_t(s[3]-w));
      auto* header=stage.controls.data()+j*frame/4;
      header[0]=op.backward?5:4;header[1]=uint32_t(amount);header[2]=1;header[3]=uint32_t(count);
      header[8]=uint32_t(s[1]);header[9]=uint32_t(lanes);
      x.add(row_copy::pixel(source,s,b,0,h,w),j*frame+256,lanes*2,amount,source.row_stride*2,lanes*2);
      for(int64_t c=0;c<s[1];++c) {
        const auto offset=2*((b*s[1]+c)*spatial+h*s[3]+w);
        y.add(offset,j*frame+1280+c*pixels*2,amount*2,1,amount*2,amount*2);
      }
      if(op.backward) {
        seed.add(0,j*frame+16,4,1,4,4);
        stage.write.add(j*frame,row_copy::pixel(*output,s,b,0,h,w),lanes*2,amount,lanes*2,output->row_stride*2);
      } else stage.write.add(j*frame,(first+j)*4,4,1,4,4);
    }
    stage.reads.push_back({Buffer::Rows,std::move(x)});stage.reads.push_back({Buffer::Target,std::move(y)});
    if(op.backward)stage.reads.push_back({Buffer::Seed,std::move(seed)});
    result.stages.push_back(std::move(stage));
  }
  if(!op.backward)
    fp32_fold::reduce(result.stages,tasks,{uint32_t(count),true},Buffer::Partial0,Buffer::Partial1,Buffer::Result);
  return result;
}
} // namespace bf16_mse_plan
