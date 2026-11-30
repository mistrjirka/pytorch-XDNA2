#pragma once
#include "pixel_columns.h"
#include "dw_stream.h"
#include "state_rows.h"
#include "step_graph.h"

namespace image_linear {
// Logical roots are independent of bounded engine matrices. No Matrix,
// FlatGradient or parameter-pack envelope is widened by this declaration.
enum class Direction { Forward, InputGradient, WeightGradient, BiasGradient };
inline int64_t elements(const step_graph::Tensor& tensor) {
  int64_t result=1;
  for(auto n:tensor.sizes) {
    if(n<=0)throw std::invalid_argument("image Linear needs positive logical dimensions");
    result=adam_layout::layout_product(result,n);
  }
  return result;
}
inline bool whole_bf16(const step_graph::Tensor& view) {
  return view.xdna && view.dtype=="BFloat16" && !view.offset && step_graph::contiguous(view);
}
// A row producer independently supplies its physical image. A consumer view
// can reshape its canonical logical order, but can never declare rows itself.
inline bool whole_reshape(const step_graph::Tensor& parent,const step_graph::Tensor& read) {
  return whole_bf16(parent) && whole_bf16(read) && elements(parent)==elements(read);
}
// A current flat optimizer request supplies the whole field declaration at
// its write event. Pre-flush metadata describes the previous value and must
// not be used to invent the new writer's layout.
inline std::optional<step_graph::FieldRoot> written_flat_field(const step_graph::Dataflow& flow,
    const step_graph::Read& read,size_t writer,const step_graph::Read& target,size_t role) {
  if(read.producer!=writer || writer>=flow.writes.size() || read.view.sid<0 || read.view.sid!=target.view.sid || role>=3 ||
      !whole_reshape(target.view,read.view) || (target.view.field_root &&
          target.view.field_root->values!=elements(target.view)))return std::nullopt;
  const step_graph::Write* write=nullptr;
  for(const auto& candidate:flow.writes[writer])if(candidate.view.sid==read.view.sid) {
    if(write)return std::nullopt;
    write=&candidate;
  }
  const auto* argument=write?std::get_if<step_graph::Argument>(&write->origin):nullptr;
  if(!argument || argument->index!=target.argument.index || argument->elements!=target.argument.elements ||
      !whole_reshape(write->view,target.view))return std::nullopt;
  return step_graph::FieldRoot{elements(target.view),role};
}
inline size_t source_line(size_t word,size_t bytes,bool raw) {
  if(bytes%2 || word>=bytes/2 || (raw && (word%2 || bytes/2-word<2)))
    throw std::invalid_argument("image Linear source pair exceeds its owner");
  const auto line=word/bf16_gather::kLineWords*bf16_gather::kLineWords;
  if(bytes/2-line<bf16_gather::kLineWords)
    throw std::invalid_argument("image Linear source line exceeds its owner");
  return line;
}
struct Tile { int64_t batch, batches, output, outputs, q, columns; };
// Publication writes device-aligned BF16 pairs. Reject duplicate or partial
// writers before compiling a stream. Distinct bands own disjoint batch rows
// or disjoint original output ranges (128 * K always ends on a pair).
inline void check_pairs(const std::vector<size_t>& words,size_t source_bytes,size_t target_bytes) {
  if(words.empty() || words.size()%2 || words.size()>source_bytes/2)
    throw std::invalid_argument("image Linear stitch has no aligned complete pairs");
  std::vector<size_t> starts;
  starts.reserve(words.size()/2);
  for(size_t i=0;i<words.size();i+=2) {
    if(words[i]%2 || words[i]>=target_bytes/2 || words[i+1]!=words[i]+1 || words[i+1]>=target_bytes/2)
      throw std::invalid_argument("image Linear stitch has an out-of-bounds or partial physical word");
    starts.push_back(words[i]);
  }
  std::sort(starts.begin(),starts.end());
  if(std::adjacent_find(starts.begin(),starts.end())!=starts.end())
    throw std::invalid_argument("image Linear stitch has overlapping physical writers");
}
struct Root {
  std::array<int64_t,4> image;
  int64_t outputs;
  pixel_columns::Layout columns;
  Root(std::array<int64_t,4> shape,int64_t count)
      :image(shape),outputs(count),columns(shape[1],adam_layout::layout_product(shape[2],shape[3])) {
    for(auto n:image)if(n<=0)throw std::invalid_argument("image Linear needs positive whole image dimensions");
    if(outputs<=0)throw std::invalid_argument("image Linear needs positive output features");
    // The existing flat field/gather integer contract, not an engine-channel
    // limit. Output tiling covers 4096 and beyond subject to this root bound.
    const auto parameters=adam_layout::layout_product(outputs,columns.logical_columns());
    if(parameters>INT32_MAX)throw std::invalid_argument("image Linear root exceeds flat field index bounds");
    (void)adam_layout::layout_product(image[0],columns.physical_columns());
    (void)adam_layout::layout_product(image[0],outputs);
    const auto raster = adam_layout::layout_product(image[0], adam_layout::layout_product(
        adam_layout::layout_sum(image[2],2), adam_layout::layout_sum(image[3],2)));
    constexpr auto max_rows=dw_stream::kMaxGroups*dw_stream::kGroupOutRows;
    if(raster>max_rows || image[0]>max_rows/9)
      throw std::invalid_argument("image Linear exceeds the declared output row grid");
    (void)state_rows::Geometry{image[0],image[1],image[2],image[3],raster};
    (void)state_rows::Geometry{image[0],outputs,1,1,image[0]*9};
  }
  int64_t parameters()const{return adam_layout::layout_product(outputs,columns.logical_columns());}
};
struct Reduction {
  int64_t values,height,wp=66,groups,rows;
  static int64_t height_for(int64_t count) {
    if(count<=0)throw std::invalid_argument("image Linear needs a positive reduction");
    return (count-1)/64+1;
  }
  explicit Reduction(int64_t count):values(count),height(height_for(count)),
      groups((adam_layout::layout_product(height+2,wp)-1)/dw_stream::kGroupOutRows+1),
      rows(adam_layout::layout_sum(adam_layout::layout_product(groups,dw_stream::kGroupOutRows),dw_stream::direct_tail(wp))) {
    if(values<=0 || groups>dw_stream::kMaxGroups)
      throw std::invalid_argument("image Linear full FP32 reduction exceeds DW groups");
    // Every local DW source is one declared region. Full logical roots may
    // span many independently checked source windows, but local matrices may not.
    if(adam_layout::layout_product(rows,256)>(int64_t(1)<<28))
      throw std::invalid_argument("image Linear local reduction exceeds one DMA region");
  }
  int64_t physical(int64_t logical) const {
    if(logical<0 || logical>=values)throw std::invalid_argument("image Linear reduction index exceeds its root");
    return (logical/64+1)*wp+logical%64+1;
  }
  std::optional<int64_t> logical(int64_t physical)const {
    if(physical<0 || physical>=rows)return {};
    const auto y=physical/wp-1,x=physical%wp-1;
    if(y<0 || y>=height || x<0 || x>=64)return {};
    const auto value=y*64+x;
    return value<values?std::optional<int64_t>{value}:std::nullopt;
  }
};
struct Plan {
  Root root;
  Direction direction;
  Reduction reduction;
  bool bias;
  Plan(Root shape,Direction operation,bool add_bias=false)
      :root(std::move(shape)),direction(operation),
       reduction(operation==Direction::Forward?root.columns.physical_columns():
           operation==Direction::InputGradient?root.outputs:root.image[0]),bias(add_bias) {
    if(bias && direction!=Direction::Forward)throw std::invalid_argument("only forward image Linear adds bias");
  }
  template<class F>void tiles(F emit)const {
    const auto batch_step=direction==Direction::BiasGradient?1:64;
    const auto batches=direction==Direction::Forward || direction==Direction::InputGradient?root.image[0]:1;
    const auto outputs=direction==Direction::InputGradient?1:root.outputs;
    const auto columns=direction==Direction::Forward || direction==Direction::BiasGradient?1:root.columns.physical_columns();
    for(int64_t b=0;b<batches;b+=batch_step)for(int64_t o=0;o<outputs;o+=128)for(int64_t q=0;q<columns;q+=128)
      emit(Tile{b,std::min<int64_t>(batch_step,batches-b),o,std::min<int64_t>(128,outputs-o),q,std::min<int64_t>(128,columns-q)});
  }
  int64_t band(const Tile& tile)const {
    return direction==Direction::WeightGradient || direction==Direction::BiasGradient ? tile.output/128 : tile.batch/64;
  }
  int64_t slot(const Tile& tile)const {
    if(direction==Direction::InputGradient || direction==Direction::WeightGradient)return tile.q/128;
    return direction==Direction::Forward?tile.output/128:0;
  }
  // Logical original-image and original-coefficient ordinals only. The caller
  // separately binds independently declared source rows/fields and stamps.
  int64_t image_index(int64_t batch,int64_t q)const {
    const auto original=root.columns.original_column(q);
    if(batch<0 || batch>=root.image[0] || !original)throw std::invalid_argument("image Linear image index exceeds root");
    return batch*root.columns.logical_columns()+*original;
  }
  int64_t weight_index(int64_t output,int64_t q)const {
    const auto original=root.columns.original_column(q);
    if(output<0 || output>=root.outputs || !original)throw std::invalid_argument("image Linear coefficient exceeds root");
    return output*root.columns.logical_columns()+*original;
  }
};
} // namespace image_linear
