#pragma once

#include "state_rows.h"
#include "raw_gradient_layout.h"
#include "step_graph.h"
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace gradient_norm {
// These are physical reduction frames, not readiness or producer authority.
// The caller retains/validates the original stamped gather owner through bind.
enum class Phase { Square, Fold, Singleton };
// Scalar out publication may replace only the complete logical scalar, never
// a one-value view into a larger parent field or tensor allocation.
inline bool whole_scalar_output(const step_graph::Tensor& view,size_t storage_bytes,size_t allocation_bytes) {
  return view.xdna && view.dtype=="BFloat16" && view.sizes.empty() && view.strides.empty() &&
      view.offset==0 && storage_bytes==sizeof(uint16_t) && allocation_bytes>=storage_bytes;
}
struct Window {
  int64_t values;
  Phase phase;
  size_t first, count;
  int field; // -1 contiguous, otherwise packed BF16 P/M/V (Flat order)
  static constexpr size_t lanes=256, workers=32, output_bytes=128;

  Window(int64_t n,Phase p,size_t start,size_t length,int source_field=-1)
      :values(n),phase(p),first(start),count(length),field(source_field) {
    if(field < -1 || field>2 || (p==Phase::Fold && field!=-1) ||
       n<=0 || n>=INT64_MAX/4 || (p==Phase::Singleton && n!=1) ||
       !length || length>workers || start%workers || start>=tiles() || length>tiles()-start)
      throw std::invalid_argument("norm reduction window exceeds its values");
  }
  size_t tiles() const { return (size_t(values)+lanes-1)/lanes; }
  size_t element_bytes() const { return phase==Phase::Fold ? 4 : 2; }
  parameter_pack::SourceView source_view() const {
    const size_t end=std::min((first+count)*lanes,size_t(values));
    const size_t low=source_offset(first*lanes),high=source_offset(end-1)+element_bytes();
    return {low,(high-low+3)/4*4};
  }
  size_t source_offset(size_t ordinal) const {
    return field==-1 ? ordinal*element_bytes() :
        (parameter_pack::parameter_word(int64_t(ordinal))+size_t(field)*adam_layout::kChunk)*2;
  }
  std::string phase_name() const {
    return phase==Phase::Square ? "square" : phase==Phase::Fold ? "fold" : "singleton";
  }
  std::string key() const {
    return "norm_v"+std::to_string(values)+"_"+phase_name()+
        "_i"+std::to_string(first)+"_n"+std::to_string(count)+"_f"+std::to_string(field);
  }
  std::string args() const {
    return " --norm-values "+std::to_string(values)+" --norm-phase "+phase_name()+
        " --first "+std::to_string(first)+" --count "+std::to_string(count)+" --norm-field "+std::to_string(field);
  }
  std::array<int32_t,workers*16> controls() const {
    std::array<int32_t,workers*16> result{};
    for(size_t tile=0;tile<workers;++tile) {
      result[tile*16]=tile<count ? int32_t(std::min(lanes,size_t(values)-(first+tile)*lanes)) : 0;
      result[tile*16+1]=int32_t(phase==Phase::Singleton);
      result[tile*16+14]=phase==Phase::Fold ? 6 : 5;
    }
    return result;
  }
};
using RawRead=bf16_gradient::ReadSource<raw_gradient_layout::Source>;
struct RawWindow : bf16_gradient::Window<RawRead> {
  using Base=bf16_gradient::Window<RawRead>;
  RawWindow(RawRead input,size_t first,size_t count)
      :Base(std::move(input),state_fields::Flat{},first,count,state_fields::Field::Parameter) {
    for(size_t worker=0;worker<32;++worker)controls[worker*state_rows::kControlWords+28]=4;
  }
  std::string key(const state_rows::Phase& phase) const {
    const auto identity=source.root.descriptor()+"|"+source.view_text(',');
    return "norm_raw_a"+parameter_matrix::compact_key(identity)+"_i"+std::to_string(first)+
        "_n"+std::to_string(count)+"_"+phase_name(phase)+std::to_string(phase_index(phase));
  }
  std::pair<std::string,std::string> stream(const state_rows::Phase& phase) const {
    return state_rows::reusable_stream(*this,phase,{count,1});
  }
  std::string args(const state_rows::Phase& phase) const {
    return "--norm-raw-source "+source.root.descriptor()+" --first "+std::to_string(first)+
        " --count "+std::to_string(count)+" --norm-raw-phase "+phase_name(phase)+
        " --norm-raw-window "+std::to_string(phase_index(phase))+
        (source.view?" --gradient-read-view "+source.view_text(','):"");
  }
};

struct Level {
  int64_t values;
  Phase phase;
  int field;
  size_t partials() const { return (size_t(values)+Window::lanes-1)/Window::lanes; }
  // Every level needs at least a word-aligned source and 128-byte output
  // batches. The last batch's unused worker outputs are zero, never read.
  size_t output_size() const { return ((partials()+31)/32)*Window::output_bytes; }
  std::vector<Window> windows() const {
    std::vector<Window> result;
    for(size_t first=0;first<partials();first+=Window::workers)
      result.emplace_back(values,phase,first,std::min(Window::workers,partials()-first),field);
    return result;
  }
};
inline std::vector<Level> levels(int64_t values,int field=-1) {
  if(values<=0 || values>=INT64_MAX/4 || field < -1 || field>2)
    throw std::invalid_argument("norm needs a positive checked value count");
  std::vector<Level> result;
  auto phase=values==1 ? Phase::Singleton : Phase::Square;
  for(;;) {
    result.push_back({values,phase,field});
    const auto next=result.back().partials();
    if(next==1) return result;
    values=int64_t(next);phase=Phase::Fold;field=-1;
  }
}
} // namespace gradient_norm
