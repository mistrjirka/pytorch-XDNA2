#pragma once

#include "state_field_view.h"
#include "conv_input_geometry.h"
#include <optional>
#include <variant>
#include <type_traits>

namespace state_field_mapping {
// Phase channels are a read map, not an alias with invented tensor strides.
struct SpatialPhases {
  state_field_view::View source;
  int64_t height_factor, width_factor, channel_stride;
  std::array<int64_t,4> sizes;
  int64_t values;

  SpatialPhases(state_field_view::View view,int64_t y,int64_t x,int64_t channels)
      : source(std::move(view)),height_factor(y),width_factor(x),channel_stride(channels),sizes(source.image_sizes()),values(1) {
    if (y<=0 || x<=0 || channels<source.sizes[1] || source.sizes[2]%y || source.sizes[3]%x)
      throw std::invalid_argument("state field phases need complete spatial groups and channel padding");
    sizes[1]=adam_layout::layout_product(adam_layout::layout_product(y,x),channels);
    sizes[2]/=y;sizes[3]/=x;
    for (auto size:sizes) values=adam_layout::layout_product(values,size);
  }
  std::optional<int64_t> storage_index(int64_t logical) const {
    if (logical<0 || logical>=values) throw std::out_of_range("state field phase index is outside its value");
    const auto x=logical%sizes[3];logical/=sizes[3];
    const auto y=logical%sizes[2];logical/=sizes[2];
    const auto channel=logical%sizes[1],batch=logical/sizes[1];
    const auto phase=channel/channel_stride,c=channel%channel_stride;
    if (c>=source.sizes[1]) return std::nullopt;
    const auto sy=y*height_factor+phase/width_factor,sx=x*width_factor+phase%width_factor;
    return source.storage_index(((batch*source.sizes[1]+c)*source.sizes[2]+sy)*source.sizes[3]+sx);
  }
};
// The channel order matches im2col: source channel, kernel row, kernel column.
// Out-of-image taps are zeros, not reads from a neighboring storage view.
struct SpatialWindows {
  state_field_view::View source;
  int64_t kernel, stride, padding;
  std::array<int64_t,4> sizes;
  int64_t values=1;

  SpatialWindows(state_field_view::View view,int64_t k,int64_t step,int64_t pad)
      : source(std::move(view)),kernel(k),stride(step),padding(pad),sizes(source.image_sizes()) {
    sizes[2]=conv_input_geometry::output_axis(source.sizes[2],kernel,stride,padding);
    sizes[3]=conv_input_geometry::output_axis(source.sizes[3],kernel,stride,padding);
    sizes[1]=adam_layout::layout_product(adam_layout::layout_product(sizes[1],kernel),kernel);
    for (auto size:sizes) values=adam_layout::layout_product(values,size);
  }
  std::optional<int64_t> storage_index(int64_t logical) const {
    if (logical<0 || logical>=values) throw std::out_of_range("state field window index is outside its value");
    const auto x=logical%sizes[3];logical/=sizes[3];
    const auto y=logical%sizes[2];logical/=sizes[2];
    const auto channel=logical%sizes[1],batch=logical/sizes[1];
    const auto tap=channel%(kernel*kernel),c=channel/(kernel*kernel);
    const auto sy=y*stride+tap/kernel-padding,sx=x*stride+tap%kernel-padding;
    if (sy<0 || sx<0 || sy>=source.sizes[2] || sx>=source.sizes[3]) return std::nullopt;
    return source.storage_index(((batch*source.sizes[1]+c)*source.sizes[2]+sy)*source.sizes[3]+sx);
  }
};
using Read=std::variant<state_field_view::View,SpatialPhases,SpatialWindows>;
inline std::array<int64_t,4> sizes(const Read& read) {
  return std::visit([](const auto& value)->std::array<int64_t,4> {
    if constexpr(std::is_same_v<std::decay_t<decltype(value)>,state_field_view::View>) return value.image_sizes();
    else return value.sizes;
  },read);
}
inline int64_t values(const Read& read) {
  return std::visit([](const auto& value){return value.values;},read);
}
inline const state_field_view::View& source(const Read& read) {
  return std::visit([](const auto& value)->const state_field_view::View& {
    if constexpr(std::is_same_v<std::decay_t<decltype(value)>,state_field_view::View>) return value;
    else return value.source;
  },read);
}
inline std::optional<int64_t> storage_index(const Read& read,int64_t logical) {
  return std::visit([&](const auto& value)->std::optional<int64_t> {return value.storage_index(logical);},read);
}
} // namespace state_field_mapping
