#pragma once

#include "state_rows.h"
#include <cstring>

namespace bf16_gradient {
// A read belongs to an independently described root. Its strides do not
// describe that root's shape or physical layout.
template<class Root>
struct ReadSource {
  Root root;
  std::optional<state_field_view::View> view;
  int64_t values;
  ReadSource(Root input,std::optional<state_field_view::View> read={})
      :root(std::move(input)),view(std::move(read)),values(view?view->values:root.values) {
    if(view && view->root_values!=root.values)
      throw std::invalid_argument("gradient view differs from its actual root");
  }
  size_t bytes() const { return root.bytes(); }
  size_t word(int64_t logical) const { return root.word(view?view->storage_index(logical):logical); }
  void validate_target(const state_fields::Order& order) const {
    if(!view) {root.validate_target(order);return;}
    if(const auto* native=std::get_if<state_fields::Native>(&order);
       native && view->sizes!=std::vector<int64_t>{native->cout,native->cin,3,3})
      throw std::invalid_argument("gradient view differs from its native destination");
  }
  std::string option_prefix() const { return root.option_prefix(); }
  std::string view_text(char separator) const {
    if(!view)return {};
    // Preserve the original four-axis descriptor and cache key byte-for-byte.
    std::string text=view->sizes.size()==4 ? "" : "r"+std::to_string(view->sizes.size())+separator;
    text+=std::to_string(view->offset);
    for(const auto value:view->sizes)text+=separator+std::to_string(value);
    for(const auto value:view->strides)text+=separator+std::to_string(value);
    return text;
  }
  std::string key_prefix() const {
    if(!view)return root.key_prefix();
    return root.key_prefix()+(view->sizes.size()==4 ? "_j"+view_text('-') :
        "_jh"+parameter_matrix::compact_key(view_text(',')));
  }
  std::string args_prefix() const { return root.args_prefix()+(view?" --gradient-read-view "+view_text(','):""); }
};

// Source maps logical gradient values to actual physical halfwords. Target
// order is independent: equal value counts do not imply equal state layouts.
template<class Source>
struct Window {
  Source source;
  state_fields::Order target_order;
  size_t first,count;
  std::optional<state_fields::Field> destination_field;
  std::vector<uint16_t> controls;
  std::vector<state_rows::SourceWindow> sources;

  Window(Source input,state_fields::Order order,size_t start,size_t length,
         std::optional<state_fields::Field> destination={})
      :source(std::move(input)),target_order(order),first(start),count(length),destination_field(destination) {
    if (std::holds_alternative<state_fields::Dense>(target_order))
      throw std::invalid_argument("legacy BF16 gradient gather cannot write Dense state");
    if(destination_field && size_t(*destination_field)>=3)
      throw std::invalid_argument("BF16 field destination is not P/M/V");
    const size_t tiles=(size_t(source.values)+state_rows::kValues-1)/state_rows::kValues;
    if(!count || count>32 || first%32 || first>=tiles || count>tiles-first)
      throw std::invalid_argument("gradient gather window exceeds its values");
    const auto* native=std::get_if<state_fields::Native>(&target_order);
    if(native && (native->cin<=0 || native->cout<=0 || native->cin%128 || native->cout%128 ||
        adam_layout::layout_product(adam_layout::layout_product(native->cin,native->cout),9)!=source.values))
      throw std::invalid_argument("gradient gather differs from its native destination");
    source.validate_target(target_order);
    controls.assign(32*state_rows::kControlWords+32*32,0);
    for(size_t tile=0;tile<32;++tile) {
      std::array<int32_t,16> widen{};
      widen[0]=widen[1]=int32_t(state_rows::kValues);widen[14]=2;
      std::memcpy(controls.data()+32*state_rows::kControlWords+tile*32,widen.data(),64);
    }
    std::vector<bf16_gather::Copy> copies;
    for(size_t tile=0;tile<32;++tile) {
      auto* header=controls.data()+tile*state_rows::kControlWords;
      header[28]=3;
      std::fill(header+32,header+state_rows::kControlWords,uint16_t(0xffff));
      if(tile>=count) continue;
      std::array<std::optional<size_t>,state_rows::kValues> words{};
      for(size_t lane=0;lane<words.size();++lane) {
        const size_t ordinal=(first+tile)*state_rows::kValues+lane;
        if(ordinal>=size_t(source.values)) continue;
        const auto logical=native ? parameter_matrix::logical_index(native->cin,native->cout,3,int64_t(ordinal),
            parameter_matrix::StateOrder::Tiled) : int64_t(ordinal);
        words[lane]=source.word(logical);
      }
      const auto gathered=bf16_gather::gather_words(words,source.bytes()/2);
      std::copy(gathered.indices.begin(),gathered.indices.end(),header+32);
      for(const auto& part:gathered.inputs)
        copies.push_back({part.source,(tile+1)*state_rows::kInputWords+part.target,part.values});
    }
    sources=bf16_gather::source_windows<state_rows::SourceWindow>(std::move(copies),source.bytes(),state_rows::kRegion);
  }
  parameter_pack::SourceView source_view(const state_rows::Phase& phase) const {
    if(const auto* gather=std::get_if<state_rows::Gather>(&phase)) return sources.at(gather->window).view;
    return {0,32};
  }
  parameter_pack::SourceView target_view() const {
    return {size_t(adam_layout::layout_product(int64_t(first/4),adam_layout::kInObj*2)),
            size_t(adam_layout::layout_product(int64_t((count+3)/4),adam_layout::kInObj*2))};
  }
  std::vector<state_rows::Phase> phases() const {
    std::vector<state_rows::Phase> result{state_rows::Initialize{}};
    for(size_t i=0;i<sources.size();++i) result.emplace_back(state_rows::Gather{i});
    result.emplace_back(state_rows::Finish{});return result;
  }
  std::string phase_name(const state_rows::Phase& phase) const {
    return std::holds_alternative<state_rows::Initialize>(phase)?"init":
        std::holds_alternative<state_rows::Gather>(phase)?"gather":"finish";
  }
  size_t phase_index(const state_rows::Phase& phase) const {
    const auto* gather=std::get_if<state_rows::Gather>(&phase);return gather?gather->window:0;
  }
  std::string key(const state_rows::Phase& phase) const {
    const auto n=[](auto value){return std::to_string(value);};
    const auto* native=std::get_if<state_fields::Native>(&target_order);
    return source.key_prefix()+"_q"+n(native?native->cin:0)+"-"+n(native?native->cout:0)+
        (destination_field ? "_b"+n(size_t(*destination_field)) : "")+"_i"+n(first)+"_n"+n(count)+"_"+phase_name(phase)+n(phase_index(phase));
  }
  // Compiler streams depend on the phase's relative DMA copies, not on the
  // absolute source/destination BO offsets or on the runtime control words.
  // Retain an existing valid compiler descriptor as the representative.
  std::pair<std::string,std::string> stream(const state_rows::Phase& phase) const {
    return state_rows::reusable_stream(*this,phase,{count,destination_field ? size_t(*destination_field)+1 : 0});
  }
  std::string args(const state_rows::Phase& phase) const {
    const auto n=[](auto value){return std::to_string(value);};
    const auto* native=std::get_if<state_fields::Native>(&target_order);
    const auto prefix=" --"+source.option_prefix();
    return source.args_prefix()+(destination_field ? prefix+"-destination "+n(size_t(*destination_field)) : "")+
        prefix+"-native-cin "+n(native?native->cin:0)+
        prefix+"-native-cout "+n(native?native->cout:0)+" --first "+n(first)+" --count "+n(count)+
        prefix+"-phase "+phase_name(phase)+prefix+"-window "+n(phase_index(phase));
  }
};
} // namespace bf16_gradient
