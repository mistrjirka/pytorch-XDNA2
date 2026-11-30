#pragma once

#include "adam_layout.h"
#include <algorithm>
#include <array>
#include <vector>
#include <utility>

namespace state_field_view {
// Read-only Torch storage coordinates within an independently stamped field.
// The full field supplies the bound. Slice strides never invent a parent shape.
struct View {
  int64_t root_values, offset, values;
  std::vector<int64_t> sizes, strides;

  View(int64_t root,int64_t start,std::vector<int64_t> shape,std::vector<int64_t> steps)
      : root_values(root),offset(start),values(1),sizes(std::move(shape)),strides(std::move(steps)) {
    if (root_values<=0 || offset<0 || offset>=root_values || sizes.size()!=strides.size())
      throw std::invalid_argument("state field view has no bounded source");
    int64_t last=offset;
    for (size_t axis=0;axis<sizes.size();++axis) {
      if (sizes[axis]<=0 || strides[axis]<0)
        throw std::invalid_argument("state field view needs positive sizes and nonnegative strides");
      values=adam_layout::layout_product(values,sizes[axis]);
      last=adam_layout::layout_sum(last,adam_layout::layout_product(sizes[axis]-1,strides[axis]));
    }
    if (last>=root_values) throw std::invalid_argument("state field view exceeds its logical owner");
    const auto chunks=root_values/adam_layout::kChunk+(root_values%adam_layout::kChunk!=0);
    (void)adam_layout::layout_product(adam_layout::layout_product(chunks,adam_layout::kInObj),2);
  }
  template<size_t N>
  View(int64_t root,int64_t start,const std::array<int64_t,N>& shape,const std::array<int64_t,N>& steps)
      : View(root,start,std::vector<int64_t>(shape.begin(),shape.end()),
                        std::vector<int64_t>(steps.begin(),steps.end())) {}
  std::array<int64_t,4> image_sizes() const {
    if (sizes.size()!=4) throw std::invalid_argument("state field image needs four dimensions");
    return {sizes[0],sizes[1],sizes[2],sizes[3]};
  }
  View subsample(const std::vector<int64_t>& steps) const {
    if (steps.size()!=sizes.size()) throw std::invalid_argument("state field sampling rank differs");
    auto shape=sizes, pitch=strides;
    for (size_t axis=0;axis<shape.size();++axis) {
      if (steps[axis]<=0) throw std::invalid_argument("state field sampling needs positive steps");
      shape[axis]=(shape[axis]-1)/steps[axis]+1;
      pitch[axis]=adam_layout::layout_product(pitch[axis],steps[axis]);
    }
    return View(root_values,offset,shape,pitch);
  }
  template<size_t N>
  View subsample(const std::array<int64_t,N>& steps) const {
    return subsample(std::vector<int64_t>(steps.begin(),steps.end()));
  }
  int64_t storage_index(int64_t logical) const {
    if (logical<0 || logical>=values) throw std::out_of_range("state field view index is outside its value");
    int64_t result=offset;
    for (size_t axis=sizes.size();axis--;) {
      result+=(logical%sizes[axis])*strides[axis];
      logical/=sizes[axis];
    }
    return result;
  }
  // Writable selections must be one-to-one. This checked inverse also drives
  // the device overlay; CPU code manipulates coordinates, never field values.
  std::vector<int64_t> inverse() const {
    std::vector<int64_t> result(size_t(root_values),-1);
    for(int64_t logical=0;logical<values;++logical) {
      auto& slot=result[size_t(storage_index(logical))];
      if(slot!=-1) throw std::invalid_argument("writable state field view overlaps itself");
      slot=logical;
    }
    return result;
  }
  // The same verdict as inverse() without materializing a root-sized map:
  // axes ordered by stride, each stride clearing the span of the smaller
  // ones, cannot overlap. Other layouts take the exact walk.
  void check_one_to_one() const {
    std::vector<std::pair<int64_t,int64_t>> axes;
    for(size_t axis=0;axis<sizes.size();++axis)
      if(sizes[axis]>1) axes.emplace_back(strides[axis],sizes[axis]);
    std::sort(axes.begin(),axes.end());
    int64_t span=0;
    for(const auto& [stride,size]:axes) {
      if(stride<=span) { (void)inverse(); return; }
      span+=(size-1)*stride;
    }
  }
  bool identity() const {
    if (offset || values!=root_values) return false;
    int64_t stride=1;
    for (size_t axis=sizes.size();axis--;) {
      if (sizes[axis]>1 && strides[axis]!=stride) return false;
      stride*=sizes[axis];
    }
    return true;
  }
  bool same(const View& other) const {
    return root_values==other.root_values && offset==other.offset && sizes==other.sizes && strides==other.strides;
  }
};
} // namespace state_field_view
