#pragma once
#include "step_graph.h"
#include <limits>
#include <optional>

namespace logical_norm_read {
struct Range {
  uint64_t offset, bytes;
  int64_t count;
};
inline std::optional<int64_t> size(const step_graph::Tensor& view) {
  if(!view.xdna || view.dtype!="BFloat16" || !step_graph::contiguous(view))return std::nullopt;
  int64_t count=1;
  for(auto n:view.sizes) {
    if(n<=0 || count>std::numeric_limits<int64_t>::max()/n)return std::nullopt;
    count*=n;
  }
  return count;
}
inline std::optional<Range> range(const step_graph::Tensor& view,const step_graph::Tensor& root) {
  const auto n=size(view), total=size(root);
  if(!n || !total || *n>INT32_MAX || view.sid!=root.sid || root.offset<0 || view.offset<root.offset)return std::nullopt;
  const auto first=view.offset-root.offset;
  if(first%2 || first>*total || *n>*total-first)return std::nullopt;
  return Range{uint64_t(first)*2,(uint64_t(*n)+1)/2*4,*n};
}
inline bool fits(const Range& slice,uint64_t owner_bytes,uint64_t base,uint64_t readable_bytes) {
  return !(base%4) && base<=owner_bytes && readable_bytes<=owner_bytes-base &&
      slice.offset<=readable_bytes && slice.bytes<=readable_bytes-slice.offset;
}
// Replay only graph-local output coordinates; the live publication and stamp
// are looked up by the executor at its own read event, never in the cache.
template<class Order>
inline void demand(const Order& order,size_t producer,size_t output) {
  order.at(producer)->logical_bf16_outputs.insert(output);
}
} // namespace logical_norm_read
