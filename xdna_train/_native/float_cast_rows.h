#pragma once

#include "row_copy.h"

namespace float_cast_rows {
// The logical cast result stays NCHW. Its physical publication uses the
// same single-strip raster for window consumers and direct conv dW.
inline window_inputs::OutputBuffer plan(const std::array<int64_t,4>& shape, int64_t minimum_read_rows) {
  using adam_layout::layout_product;
  using adam_layout::layout_sum;
  if (std::any_of(shape.begin(),shape.end(),[](int64_t n){return n<=0;}) || minimum_read_rows<0)
    throw std::invalid_argument("Float cast requires a positive raster");
  constexpr int64_t stride=128, group=dw_stream::kGroupOutRows;
  const auto wp=layout_sum(shape[3],2);
  const auto rows=layout_product(shape[0],layout_product(layout_sum(shape[2],2),wp));
  const auto groups=1+(rows-1)/group;
  if (groups>dw_stream::kMaxGroups)throw std::invalid_argument("Float cast raster group count exceeds dW range");
  const auto margin=wp+1;
  const auto read=std::max(minimum_read_rows,layout_sum(layout_product(groups,group),dw_stream::direct_tail(wp)));
  const auto block=layout_product(layout_sum(margin,read),stride);
  const auto blocks=1+(shape[1]-1)/stride;
  const auto bytes=layout_product(layout_product(block,blocks),2);
  if (uint64_t(bytes)>std::numeric_limits<size_t>::max())throw std::overflow_error("Float cast raster extent overflow");
  const auto storage=window_inputs::output_rows(wp,rows,stride,block,size_t(bytes));
  if (storage) {
    const auto output=window_inputs::output_buffer(*storage,size_t(blocks),size_t(block*2),
        size_t(storage->base*2),size_t(layout_product(layout_sum(margin,rows),stride*2)));
    if (output)return *output;
  }
  throw std::invalid_argument("Float cast raster exceeds its output buffer");
}
} // namespace float_cast_rows
