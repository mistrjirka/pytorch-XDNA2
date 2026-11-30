#pragma once

#include "bf16_gradient_layout.h"

namespace row_gradient_layout {
// A real completed row buffer, not logical storage capacity inferred from a view.
struct Source {
  std::array<int64_t,4> sizes;
  window_inputs::RowStorage rows;
  int64_t values;

  Source(std::array<int64_t,4> shape,window_inputs::RowStorage storage)
      : sizes(shape),rows(storage),values(adam_layout::layout_product(
          adam_layout::layout_product(shape[0],shape[1]),adam_layout::layout_product(shape[2],shape[3]))) {
    for(const auto size:sizes) if(size<=0) throw std::invalid_argument("row gradient needs a nonempty image");
    const auto wp=adam_layout::layout_sum(sizes[3],2);
    const auto extent=adam_layout::layout_product(sizes[0],adam_layout::layout_product(adam_layout::layout_sum(sizes[2],2),wp));
    if(rows.strips!=1 || rows.wp!=wp || rows.rows<extent || rows.base<0 || rows.block_stride<0 ||
       (rows.row_stride!=64 && rows.row_stride!=128) || (sizes[1]>64 && rows.row_stride!=128) ||
       (sizes[1]>128 && !rows.block_stride) || rows.bytes%2 || rows.bytes>uint64_t(std::numeric_limits<int64_t>::max()))
      throw std::invalid_argument("row gradient has no canonical source format");
    const auto last_row=adam_layout::layout_sum(adam_layout::layout_product(sizes[0]-1,adam_layout::layout_sum(sizes[2],2)),sizes[2]-1);
    const auto last_pixel=adam_layout::layout_sum(adam_layout::layout_product(last_row,wp),sizes[3]-1);
    const auto block_span=adam_layout::layout_sum(adam_layout::layout_product(last_pixel,rows.row_stride),std::min<int64_t>(128,sizes[1]));
    if(sizes[1]>128 && rows.block_stride<block_span)
      throw std::invalid_argument("row gradient channel planes overlap");
    (void)word(values-1);
  }

  size_t word(int64_t logical) const {
    if(logical<0 || logical>=values) throw std::invalid_argument("row gradient index exceeds its source");
    using adam_layout::layout_product;
    using adam_layout::layout_sum;
    const auto plane=layout_product(sizes[2],sizes[3]);
    const auto channel=logical/plane%sizes[1],batch=logical/plane/sizes[1],pixel=logical%plane;
    const auto row=layout_sum(layout_product(batch,layout_sum(sizes[2],2)),pixel/sizes[3]);
    const auto position=layout_sum(layout_product(row,rows.wp),pixel%sizes[3]);
    const auto offset=layout_sum(rows.base,layout_sum(layout_product(channel/128,rows.block_stride),
        layout_sum(layout_product(position,rows.row_stride),channel%128)));
    if(uint64_t(offset)>=rows.bytes/2) throw std::invalid_argument("row gradient exceeds its physical buffer");
    return size_t(offset);
  }
  size_t bytes() const { return rows.bytes; }
  void validate_target(const state_fields::Order& order) const {
    if(const auto* native=std::get_if<state_fields::Native>(&order);
       native && sizes!=std::array<int64_t,4>{native->cout,native->cin,3,3})
      throw std::invalid_argument("row gradient differs from its native destination");
  }
  std::string option_prefix() const { return "gradient-row"; }
  std::string key_prefix() const {
    const auto n=[](auto value){return std::to_string(value);};
    return "row_gradient_b"+n(sizes[0])+"_c"+n(sizes[1])+"_h"+n(sizes[2])+"_w"+n(sizes[3])+
        "_r"+n(rows.rows)+"_s"+n(rows.row_stride)+"_d"+n(rows.block_stride)+"_o"+n(rows.base)+"_v"+n(rows.bytes);
  }
  std::string args_prefix() const {
    const auto n=[](auto value){return std::to_string(value);};
    return "--gradient-row-batch "+n(sizes[0])+" --gradient-row-channels "+n(sizes[1])+
        " --gradient-row-height "+n(sizes[2])+" --gradient-row-width "+n(sizes[3])+
        " --gradient-row-read-rows "+n(rows.rows)+" --gradient-row-stride "+n(rows.row_stride)+
        " --gradient-row-block-stride "+n(rows.block_stride)+" --gradient-row-base "+n(rows.base)+" --gradient-row-bytes "+n(rows.bytes);
  }
};
using Window=bf16_gradient::Window<Source>;
} // namespace row_gradient_layout
