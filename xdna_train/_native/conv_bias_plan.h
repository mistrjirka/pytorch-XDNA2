#pragma once
#include "fp32_fold.h"
#include <array>

// Copy exact published BF16 row bits before widening and reducing per channel.
namespace conv_bias_plan {
enum class Buffer { Rows, Values, Partial0, Partial1, Sums, Result };
struct Stage {
  size_t tasks;
  std::vector<uint32_t> controls;
  Buffer source, destination;
  row_copy::Plan read, write;
  row_copy::BoundPlan headers, input, output;
  Stage(size_t n, Buffer src, Buffer dst, size_t source_bytes, size_t dest_bytes)
      : tasks(n), controls(n * 8, 0), source(src), destination(dst),
        read{source_bytes, n * fp32_fold::frame, {}}, write{n * fp32_fold::frame, dest_bytes, {}},
        headers{{0,0,{}},0,0}, input{{0,0,{}},0,0}, output{{0,0,{}},0,0} {}
  uint32_t* header(size_t task) { return controls.data() + task * 8; }
  std::string key() const { return "n" + std::to_string(tasks); }
  std::string args() const { return "--tasks " + std::to_string(tasks); }
};
struct Plan {
  size_t values_bytes, partial_bytes, sums_bytes, result_bytes;
  std::vector<uint32_t> controls;
  std::vector<Stage> stages;
};
inline Plan make(const std::array<int64_t,4>& shape, const window_inputs::RowStorage& rows) {
  using adam_layout::layout_product;
  using adam_layout::layout_sum;
  for (auto n : shape) if (n <= 0) throw std::invalid_argument("bias reduction needs positive NCHW");
  const auto channels = shape[1];
  if ((channels & 1) || channels > 1024) throw std::invalid_argument("bias reduction needs bounded even channels");
  // row_copy::pixel uses these padded dimensions; validate them before its
  // direct width+2 expression and before constructing any stage.
  (void)layout_sum(shape[2],2); (void)layout_sum(shape[3],2);
  const auto pixels = layout_product(shape[0], layout_product(shape[2], shape[3]));
  const auto parts = (pixels-1)/128+1;
  const size_t c = size_t(channels), p = size_t(pixels), first_parts = size_t(parts);
  const size_t partial_bytes = size_t(layout_product(layout_product(channels, parts), 4));
  if (partial_bytes > (size_t(1) << 28)) throw std::invalid_argument("bias partials exceed bounded device storage");
  // Exact header tasks: widen every pixel/channel block, fold every channel
  // of each first-level part, then each upper fold and final narrow frame.
  int64_t tasks=layout_sum(layout_product(pixels,(channels-1)/64+1),layout_product(channels,parts));
  for(int64_t remaining=parts;remaining>1;) {
    remaining=(remaining-1)/128+1;
    tasks=layout_sum(tasks,layout_product(channels,remaining));
  }
  tasks=layout_sum(tasks,(channels-1)/128+1);
  const auto control_bytes_checked=layout_product(tasks,32);
  if(control_bytes_checked>(int64_t(1)<<28)) throw std::invalid_argument("bias controls exceed bounded storage");
  // Check each channel block's last raster position. This remains valid even
  // for a declared block stride smaller than a whole preceding plane.
  for(int64_t channel=0;channel<channels;channel+=64) {
    const auto last=row_copy::pixel(rows,shape,shape[0]-1,channel,shape[2]-1,shape[3]-1);
    const auto end=layout_sum(last,layout_product(std::min<int64_t>(64,channels-channel),2));
    if(uint64_t(end)>rows.bytes) throw std::invalid_argument("bias rows exceed their physical allocation");
  }
  // A single 64-channel x 128-pixel tile replaces the whole FP32 raster.
  Plan plan{64*128*4, partial_bytes, c*4, c*2, {}, {}};
  auto add = [&](Stage&& s) {
    if (s.read.copies.size() > 16 || s.write.copies.size() > 16)
      throw std::invalid_argument("bias reduction exceeds copy descriptor bound");
    s.input = row_copy::bind_window(s.read);
    s.output = row_copy::bind_window(s.write);
    s.input.plan.description(); s.output.plan.description();
    plan.stages.push_back(std::move(s));
  };
  const size_t spatial = size_t(layout_product(shape[2], shape[3]));
  for (size_t part=0; part<first_parts; ++part) {
    const size_t first_pixel=part*128, amount=std::min(size_t(128),p-first_pixel);
    for (size_t channel=0;channel<c;channel+=64) {
      const size_t width=std::min(size_t(64),c-channel);
      for (size_t first=0;first<amount;first+=16) {
        const size_t n=std::min(size_t(16),amount-first);
        Stage s(n,Buffer::Rows,Buffer::Values,rows.bytes,plan.values_bytes);
        for(size_t j=0;j<n;++j) {
          const size_t pix=first_pixel+first+j, b=pix/spatial, local=pix%spatial;
          const auto source=row_copy::pixel(rows,shape,b,channel,local/size_t(shape[3]),local%size_t(shape[3]));
          s.header(j)[0]=fp32_fold::widen_mode; s.header(j)[1]=uint32_t(width);
          s.read.add(source,j*fp32_fold::frame+fp32_fold::value_offset,width*2,1,width*2,width*2);
          s.write.add(j*fp32_fold::frame,(first+j)*4,4,width,4,128*4);
        }
        add(std::move(s));
      }
      for(size_t first=0;first<width;first+=16) {
        const size_t n=std::min(size_t(16),width-first);
        const bool final=first_parts==1;
        Stage s(n,Buffer::Values,final?Buffer::Sums:Buffer::Partial0,
                plan.values_bytes,final?plan.sums_bytes:plan.partial_bytes);
        for(size_t j=0;j<n;++j) {
          fp32_fold::fold_header(s.header(j),amount,{1,false},false);
          s.read.add((first+j)*128*4,j*fp32_fold::frame+fp32_fold::value_offset,amount*4,1,amount*4,amount*4);
          s.write.add(j*fp32_fold::frame,((channel+first+j)*first_parts+part)*4,4,1,4,4);
        }
        add(std::move(s));
      }
    }
  }
  size_t remaining=first_parts;
  Buffer from=Buffer::Partial0,to=Buffer::Partial1;
  while(remaining>1) {
    const size_t next=(remaining+127)/128;
    const bool final=next==1;
    for(size_t first=0;first<c*next;first+=16) {
      const size_t n=std::min(size_t(16),c*next-first);
      Stage s(n,from,final?Buffer::Sums:to,plan.partial_bytes,final?plan.sums_bytes:plan.partial_bytes);
      for(size_t j=0;j<n;++j) {
        const size_t k=first+j,ch=k/next,part=k%next,offset=part*128,amount=std::min(size_t(128),remaining-offset);
        fp32_fold::fold_header(s.header(j),amount,{1,false},false);
        s.read.add((ch*remaining+offset)*4,j*fp32_fold::frame+fp32_fold::value_offset,amount*4,1,amount*4,amount*4);
        s.write.add(j*fp32_fold::frame,k*4,4,1,4,4);
      }
      add(std::move(s));
    }
    remaining=next; from=to; to=to==Buffer::Partial0?Buffer::Partial1:Buffer::Partial0;
  }
  for(size_t first=0;first<c;first+=128) {
    const size_t count=std::min(size_t(128),c-first);
    Stage s(1,Buffer::Sums,Buffer::Result,plan.sums_bytes,plan.result_bytes);
    s.header(0)[0]=1; s.header(0)[1]=uint32_t(count);
    s.read.add(first*4,fp32_fold::value_offset,count*4,1,count*4,count*4);
    s.write.add(0,first*2,count*2,1,count*2,count*2);
    add(std::move(s));
  }
  size_t control_bytes=0;
  for(const auto& s:plan.stages) control_bytes+=s.controls.size()*sizeof(uint32_t);
  if(control_bytes!=size_t(control_bytes_checked)) throw std::logic_error("bias control preflight differs from stages");
  plan.controls.reserve(control_bytes/4);
  for(auto& s:plan.stages) {
    const size_t offset=plan.controls.size()*sizeof(uint32_t);
    plan.controls.insert(plan.controls.end(),s.controls.begin(),s.controls.end());
    row_copy::Plan headers{control_bytes,s.tasks*fp32_fold::frame,{}};
    headers.add(offset,0,32,s.tasks,32,fp32_fold::frame);
    s.headers=row_copy::bind_window(headers);
    s.headers.plan.description();
    s.controls.clear();
  }
  return plan;
}
}
