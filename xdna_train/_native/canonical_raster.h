#pragma once
#include "row_copy.h"
#include "step_graph.h"

namespace canonical_raster {
// A whole contiguous NCHW tensor with one spatial position. Copy complete
// BF16 pairs into independently zeroed raster planes; padding is not sourced
// from the logical tensor.
inline row_copy::Plan plan(const step_graph::Tensor& view, size_t source_bytes,
                           const window_inputs::RowStorage& output) {
  if(!view.xdna || view.dtype!="BFloat16" || view.offset || !step_graph::contiguous(view) ||
      view.sizes.size()!=4 || view.sizes[0]<=0 || view.sizes[1]<=0 || view.sizes[1]%2 ||
      view.sizes[2]!=1 || view.sizes[3]!=1)
    throw std::invalid_argument("canonical raster requires whole even-channel 1x1 BF16");
  const auto bytes=adam_layout::layout_product(adam_layout::layout_product(view.sizes[0],view.sizes[1]),2);
  if(uint64_t(bytes)!=source_bytes)throw std::invalid_argument("canonical raster source extent changed");
  const std::array<int64_t,4> shape{view.sizes[0],view.sizes[1],1,1};
  row_copy::Plan result{source_bytes,output.bytes,{}};
  const auto source_stride=adam_layout::layout_product(shape[1],2);
  const auto target_stride=adam_layout::layout_product(output.row_stride,18); // (H+2)*(W+2)*BF16
  for(int64_t c=0;c<shape[1];c+=128) {
    const int64_t count=std::min<int64_t>(128,shape[1]-c);
    result.add(c*2,row_copy::pixel(output,shape,0,c,0,0),count*2,shape[0],source_stride,target_stride);
  }
  return result;
}
} // namespace canonical_raster
