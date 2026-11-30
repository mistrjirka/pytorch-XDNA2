#pragma once

#include "step_graph.h"
#include "window_inputs.h"

namespace row_scalar_read {
struct Point {
  step_graph::Tensor view;
  step_graph::Tensor parent;
  int64_t row,channel,rows;
};

// A scalar or expanded scalar names one storage element. Its parent shape must
// be declared independently, not recovered from the scalar's strides. The
// caller owns storage identity through its exact writer or live allocation.
// Shape-only parent metadata can therefore carry a different local id.
inline std::optional<Point> project(const step_graph::Tensor& view,const step_graph::Tensor& parent) {
  if (!parent.xdna || !view.xdna || parent.dtype!="BFloat16" || view.dtype!=parent.dtype ||
      parent.sizes.size()!=4 || parent.offset!=0 || !step_graph::contiguous(parent) ||
      view.offset<0 || view.sizes.size()>4 || view.strides.size()!=view.sizes.size()) return std::nullopt;
  bool scalar=true,expanded=true;
  for(size_t axis=0;axis<view.sizes.size();++axis) {
    if(view.sizes[axis]<=0 || view.strides[axis]<0)return std::nullopt;
    scalar=scalar && view.sizes[axis]==1;
    expanded=expanded && view.strides[axis]==0;
  }
  if(!scalar && !expanded)return std::nullopt;
  const auto limit=std::numeric_limits<int64_t>::max();
  int64_t elements=1;
  for(const auto size:parent.sizes) {
    if(size<=0 || elements>limit/size)return std::nullopt;
    elements*=size;
  }
  if(view.offset>=elements || parent.sizes[2]>limit-2 || parent.sizes[3]>limit-2)return std::nullopt;
  const int64_t hp=parent.sizes[2]+2,wp=parent.sizes[3]+2;
  if(parent.sizes[0]>limit/hp || parent.sizes[0]*hp>limit/wp)return std::nullopt;
  int64_t offset=view.offset;
  const int64_t x=offset%parent.sizes[3];offset/=parent.sizes[3];
  const int64_t y=offset%parent.sizes[2];offset/=parent.sizes[2];
  const int64_t channel=offset%parent.sizes[1],batch=offset/parent.sizes[1];
  const int64_t row=(batch*hp+y+1)*wp+x+1;
  return Point{view,parent,row,channel,parent.sizes[0]*hp*wp};
}

inline std::optional<size_t> byte_offset(const Point& point,const window_inputs::RowStorage& storage) {
  if(storage.row_stride!=64 && storage.row_stride!=128)return std::nullopt;
  if(point.channel<0 || point.channel>=point.parent.sizes[1] || point.row<0 || point.row>=point.rows)return std::nullopt;
  const int64_t blocks=(point.parent.sizes[1]-1)/storage.row_stride+1;
  if((storage.row_stride==64 && blocks!=1) || blocks>std::numeric_limits<int64_t>::max()/storage.row_stride)return std::nullopt;
  const auto start=window_inputs::read_offset(storage,{point.parent.sizes[3]+2,point.rows,
      blocks*storage.row_stride,point.rows,point.channel/storage.row_stride});
  if(!start)return std::nullopt;
  const size_t capacity=storage.bytes/sizeof(uint16_t),base=*start/sizeof(uint16_t);
  const size_t channel=size_t(point.channel%storage.row_stride);
  if(base>capacity || channel>=capacity-base || size_t(point.row)>(capacity-base-channel-1)/size_t(storage.row_stride))
    return std::nullopt;
  return (base+size_t(point.row)*size_t(storage.row_stride)+channel)*sizeof(uint16_t);
}
}  // namespace row_scalar_read
