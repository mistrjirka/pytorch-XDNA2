#pragma once

#include "conv_input_geometry.h"
#include "parameter_matrix.h"
#include "window_inputs.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace spatial_window {
// This profile is the bounded-halo fragment measured at H63. Width means
// raster positions, not bytes or logical features. A column's single shim
// descriptor strides one position between each of its four worker windows.
inline constexpr int64_t kRows = 4, kColumns = 8, kTile = 16, kWindow = 288;
inline constexpr int64_t kLaneAdvance = 1, kGroupRows = kRows*kColumns*kTile;
inline constexpr int64_t kMaxWaveGroups = 64, kMaxWaves = 4;
inline constexpr int64_t kOuterStrideWords = 1 << 20;

struct Geometry {
  int64_t batch, in_height, in_width, kernel, stride, padding;
  int64_t dilation = 1;
  int64_t span() const { return (kernel-1)*dilation+1; }
};
struct WeightGradient {
  std::array<int64_t,4> weight;
  int64_t dilation = 1;
};
struct Wave {
  int64_t groups = 0;
  std::array<int64_t, kColumns> base{};
};
struct Plan {
  Geometry geometry{};
  int64_t out_height = 0, out_width = 0;
  int64_t groups = 0, group_advance = 0;
  int64_t input_rows = 0, read_rows = 0;
  int64_t row_stride = 0, wave_count = 0;
  std::array<Wave, kMaxWaves> waves{};

  std::string bands() const {
    std::string out;
    for(int64_t i=0;i<wave_count;++i) {
      if(i) out+=',';
      out+=std::to_string(waves[i].groups);
      for(auto base:waves[i].base) out+=':'+std::to_string(base);
    }
    return out;
  }
  std::string key(int64_t cin,int64_t cout) const {
    std::string out;
    for(auto field:{geometry.batch,geometry.in_height,geometry.in_width,geometry.kernel,geometry.stride,
                    geometry.padding,row_stride,cin,cout,group_advance})
      out+=std::to_string(field)+'_';
    if (geometry.dilation!=1) out+="d"+std::to_string(geometry.dilation)+'_';
    return out+parameter_matrix::compact_key(bands());
  }
  std::string args(int64_t cin,int64_t cout) const {
    const auto n=[](auto value){return std::to_string(value);};
    return "--batch "+n(geometry.batch)+" --height "+n(geometry.in_height)+" --width "+n(geometry.in_width)+
           " --kernel "+n(geometry.kernel)+" --stride "+n(geometry.stride)+" --padding "+n(geometry.padding)+
           " --in-stride "+n(row_stride)+" --cin "+n(cin)+" --cout "+n(cout)+" --advance "+n(group_advance)+
           " --bands "+bands()+(geometry.dilation==1 ? "" : " --dilation "+n(geometry.dilation));
  }

  // This is a geometry/capacity guard only. The caller must additionally
  // prove that it owns a current resident version of this raster.
  std::optional<size_t> bind(const window_inputs::RowStorage& source, int64_t channels) const {
    if (source.row_stride != row_stride || channels > row_stride) return std::nullopt;
    return window_inputs::read_offset(source, {geometry.in_width+2,input_rows,channels,read_rows,0});
  }
};

struct Extent {
  int64_t begin, end;
};

// Enumerate only physical output row runs in this fixed-size tile. For each
// row run the minimum and maximum *valid* input tap are closed-form endpoints.
// This also handles a tile crossing a raster gutter or a batch boundary.
inline Extent tile_extent(const Plan& plan, int64_t first) {
  const auto& g=plan.geometry;
  const auto op=plan.out_width+2, ip=g.in_width+2;
  const auto oa=(plan.out_height+2)*op, ia=(g.in_height+2)*ip;
  const auto end=std::min(first+kTile,g.batch*oa);
  // Clipping the endpoints of the full tap span may keep unused rows,
  // but must cover every in-bounds point of the dilated grid.
  const auto tap_end=g.span()-1;
  const auto first_live_x=std::max<int64_t>(0,-conv_input_geometry::floor_div(tap_end-g.padding,g.stride));
  const auto last_live_x=std::min(plan.out_width-1,(g.in_width-1+g.padding)/g.stride);
  Extent span{plan.input_rows,0};
  for (auto position=first;position<end;) {
    const auto sample=position/oa, pixel=position%oa;
    const auto oy=pixel/op-1, ox=pixel%op-1;
    const auto count=std::min(end-position,op-(ox+1));
    const auto lo=std::max(ox,first_live_x), hi=std::min(ox+count-1,last_live_x);
    const auto iy=oy*g.stride-g.padding;
    if (oy>=0 && oy<plan.out_height && lo<=hi && iy<g.in_height && iy+tap_end>=0) {
      const auto x0=std::max<int64_t>(0,lo*g.stride-g.padding);
      const auto x1=std::min(g.in_width-1,hi*g.stride-g.padding+tap_end);
      const auto y0=std::max<int64_t>(0,iy), y1=std::min(g.in_height-1,iy+tap_end);
      span.begin=std::min(span.begin,sample*ia+(y0+1)*ip+x0+1);
      span.end=std::max(span.end,sample*ia+(y1+1)*ip+x1+2);
    }
    position+=count;
  }
  return span;
}

// At most four 64-group resident waves: the scan is bounded by the hardware
// profile and retains only one interval per column, not per-tile descriptors.
// Unsatisfied geometry is not admissible to this fragment; the caller can
// select a distinct rectangular or tap-split fragment without changing the
// producer's raster or changing how tensor versions are tracked.
inline std::optional<Plan> make(const Geometry& g, int64_t row_stride, int64_t guarded_rows) {
  if ((row_stride!=64 && row_stride!=128) || g.batch<=0 || g.in_height<=0 || g.in_width<=0 ||
      g.kernel<1 || (g.dilation!=1 && g.dilation!=2 && g.dilation!=4) ||
      g.padding<0 || g.stride<=0) return std::nullopt;
  // The shim outer iteration stride is in whole words. Use the same
  // representable range for geometry controls before taking any products.
  for (auto value : {g.batch,g.in_height,g.in_width,g.kernel,g.stride})
    if (value>=kOuterStrideWords) return std::nullopt;
  if (g.padding>=g.span() || g.in_height+2*g.padding<g.span() || g.in_width+2*g.padding<g.span())
    return std::nullopt;
  Plan plan{};
  plan.geometry=g;
  plan.row_stride=row_stride;
  plan.out_height=conv_input_geometry::output_axis(g.in_height,g.span(),g.stride,g.padding);
  plan.out_width=conv_input_geometry::output_axis(g.in_width,g.span(),g.stride,g.padding);
  constexpr auto max_output_rows=kMaxWaves*kMaxWaveGroups*kGroupRows;
  if (plan.out_height+2>max_output_rows/g.batch/(plan.out_width+2)) return std::nullopt;
  const auto out_rows=g.batch*(plan.out_height+2)*(plan.out_width+2);
  plan.input_rows=g.batch*(g.in_height+2)*(g.in_width+2);
  if (plan.input_rows>guarded_rows || guarded_rows<kWindow || guarded_rows>=kOuterStrideWords*2)
    return std::nullopt;
  plan.groups=(out_rows+kGroupRows-1)/kGroupRows;
  // An affine approximation to the source raster advance. Clipped tap
  // intervals, not this approximation, certify the envelope below.
  const auto denominator=plan.out_width+2;
  plan.group_advance=(kGroupRows*g.stride*(g.in_width+2)+denominator/2)/denominator;
  if (plan.group_advance*row_stride/2>=kOuterStrideWords) return std::nullopt;
  const int64_t group_max=kMaxWaveGroups;
  for (int64_t first=0;first<plan.groups;) {
    if (plan.wave_count==kMaxWaves) return std::nullopt;
    auto& wave=plan.waves[size_t(plan.wave_count++)];
    std::array<int64_t,kColumns> upper;
    upper.fill(guarded_rows-kWindow);
    while (first+wave.groups<plan.groups && wave.groups<group_max) {
      auto next=wave.base, high=upper;
      const auto delta=wave.groups*plan.group_advance;
      bool valid=true;
      for (int64_t col=0;col<kColumns && valid;++col)
        for (int64_t row=0;row<kRows;++row) {
          const auto advance=delta+row*kLaneAdvance;
          const auto t=(first+wave.groups)*kGroupRows+(col*kRows+row)*kTile;
          const auto extent=tile_extent(plan,t);
          auto& lower=next[size_t(col)];
          auto& limit=high[size_t(col)];
          limit=std::min(limit,guarded_rows-kWindow-advance);
          if (extent.begin<extent.end) {
            lower=std::max(lower,extent.end-kWindow-advance);
            limit=std::min(limit,extent.begin-advance);
          }
          if (lower>limit) { valid=false; break; }
        }
      if (!valid) break;
      wave.base=next;
      upper=high;
      ++wave.groups;
    }
    if (!wave.groups) return std::nullopt;
    plan.read_rows=std::max(plan.read_rows,*std::max_element(wave.base.begin(),wave.base.end())+
        (wave.groups-1)*plan.group_advance+(kRows-1)*kLaneAdvance+kWindow);
    first+=wave.groups;
  }
  return plan;
}
}  // namespace spatial_window
