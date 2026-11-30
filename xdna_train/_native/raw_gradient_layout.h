#pragma once

#include "bf16_gradient_layout.h"
#include "dw_stream.h"
#include "dw_output_layout.h"
#include <map>

namespace raw_gradient_layout {
// Raw FP32 format geometry, not readiness or buffer ownership. A metadata-only
// Plan may have no bound schedule yet; actual pass maps and their extent are
// still checked here. Publication, base offset and stamp checks belong to the runtime.
struct Source {
  dw_stream::FlatGradient gradient;
  int64_t effective_channels, values;
  std::vector<dw_output_layout::Pass> passes;
  size_t extent;
  std::map<std::array<int64_t,3>,size_t> writers;

  Source(dw_stream::FlatGradient projection,const dw_stream::Plan& plan,
         std::vector<dw_output_layout::Pass> actual_passes,size_t raw_bytes)
      :gradient(std::move(projection)),effective_channels(plan.cin),values(gradient.values()),
       passes(std::move(actual_passes)),extent(raw_bytes) {
    gradient.validate(plan);
    const auto expected=adam_layout::layout_product(plan.stride2 ? plan.chunks/4 : (plan.chunks+1)/2,
                                                    (plan.cochunks+1)/2);
    if(passes.empty() || (!plan.passes.empty() && passes.size()!=plan.passes.size()) || passes.size()!=size_t(expected) ||
       extent%4 || extent>uint64_t(INT64_MAX) ||
       uint64_t(expected)>extent/(dw_output_layout::pass_values*4))
      throw std::invalid_argument("raw gradient differs from its format extent/passes");
    for(size_t i=0;i<passes.size();++i) {
      const auto& pass=passes[i];
      if(pass.input_channels()!=plan.cin || pass.output_channels()!=plan.cout)
        throw std::invalid_argument("raw gradient pass differs from its producer");
      for(const auto& column:pass.sources()) if(column.input_first<effective_channels)
        if(!writers.emplace(std::array<int64_t,3>{pass.output_first(),column.input_first,column.kernel_row},i).second)
          throw std::invalid_argument("raw gradient has ambiguous physical writers");
    }
  }
  size_t bytes() const { return extent; }
  size_t word(int64_t logical) const {
    if(logical<0 || logical>=values) throw std::out_of_range("raw gradient read exceeds its logical root");
    const auto k=gradient.kernel(),tap=logical%(k*k),ci=logical/(k*k)%gradient.cin,co=logical/(k*k)/gradient.cin;
    int64_t channel=ci,y=tap/k,x=tap%k;
    if(std::holds_alternative<dw_stream::PhaseFlat>(gradient.projection) ||
       std::holds_alternative<dw_stream::FourTapFlat>(gradient.projection)) {
      const auto py=(y+1)%2,px=(x+1)%2;
      channel=((py*2+px)*(gradient.phase_stride()?gradient.phase_stride():gradient.cin))+ci;
      y=(y+1-py)/2;x=(x+1-px)/2;
    } else if(std::holds_alternative<dw_stream::ColumnFlat>(gradient.projection)) {
      channel=ci*k*k+tap;y=x=1;
    } else if(const auto* stem=std::get_if<dw_stream::StemFlat>(&gradient.projection)) {
      const auto geometry=conv_input_geometry::stem_shift(k,stem->stride,stem->padding,gradient.cin);
      const auto floor_div=[](int64_t n,int64_t d){return n/d-(n%d<0);};
      const auto qy=floor_div(y-stem->padding,stem->stride),qx=floor_div(x-stem->padding,stem->stride);
      const auto a=y-stem->padding-qy*stem->stride,b=x-stem->padding-qx*stem->stride;
      const auto gy=qy-geometry.first,gx=qx-geometry.first;
      channel=((((gy/3)*geometry.groups+gx/3)*stem->stride+a)*stem->stride+b)*gradient.cin+ci;
      y=gy%3;x=gx%3;
    } else if(const auto* pixels=std::get_if<dw_stream::PixelFlat>(&gradient.projection)) {
      channel=pixels->columns.physical_column(ci);y=x=1;
    } else if(std::holds_alternative<dw_stream::CenterFlat>(gradient.projection)) y=x=1;
    if(channel<0 || channel>=effective_channels || y<0 || y>=3 || x<0 || x>=3)
      throw std::invalid_argument("raw gradient projection exceeds its actual producer");
    const auto destination=(co*effective_channels+channel)*9+y*3+x;
    const auto found=writers.find({co/128*128,channel/64*64,y});
    if(found==writers.end()) throw std::invalid_argument("raw gradient has no physical writer");
    const auto physical=passes[found->second].source_index(destination);
    if(!physical) throw std::invalid_argument("raw gradient writer omits its logical value");
    const auto result=size_t(adam_layout::layout_product(adam_layout::layout_sum(
        adam_layout::layout_product(int64_t(found->second),dw_output_layout::pass_values),*physical),2));
    if(result>=extent/2 || extent/2-result<2 || result%2)
      throw std::invalid_argument("raw gradient has no bounded FP32 source pair");
    return result;
  }
  void validate_target(const state_fields::Order&) const {}
  std::string descriptor() const {
    int64_t a=0,b=0,c=0;
    if(const auto* p=std::get_if<dw_stream::FourTapFlat>(&gradient.projection)) a=p->phase_stride;
    if(const auto* p=std::get_if<dw_stream::ColumnFlat>(&gradient.projection)) a=p->kernel;
    if(const auto* p=std::get_if<dw_stream::StemFlat>(&gradient.projection)) {a=p->kernel;b=p->stride;c=p->padding;}
    if(const auto* p=std::get_if<dw_stream::PixelFlat>(&gradient.projection)) {a=p->columns.channels();b=p->columns.pixels();}
    std::string text;
    auto append=[&](auto value){if(!text.empty())text+=',';text+=std::to_string(value);};
    append(gradient.projection.index());append(gradient.cin);append(gradient.cout);
    append(a);append(b);append(c);append(effective_channels);append(extent);
    // Output blocks repeat each input pass's columns. Retain every actual
    // map and pass position without repeating the same twelve numbers.
    std::map<std::array<int64_t,12>,size_t> indices;
    std::vector<std::array<int64_t,12>> groups;
    std::vector<size_t> refs;
    for(const auto& pass:passes) {
      std::array<int64_t,12> group{};
      for(size_t col=0;col<6;++col) {group[2*col]=pass.sources()[col].input_first;group[2*col+1]=pass.sources()[col].kernel_row;}
      const auto inserted=indices.emplace(group,groups.size());
      if(inserted.second)groups.push_back(group);
      refs.push_back(inserted.first->second);
    }
    append(groups.size());append(passes.size());
    for(const auto& group:groups)for(const auto value:group)append(value);
    for(size_t i=0;i<passes.size();++i) {append(passes[i].output_first());append(refs[i]);}
    return text;
  }
  std::string option_prefix() const {return "raw-row";}
  std::string key_prefix() const {return "raw_rows_a"+parameter_matrix::compact_key(descriptor());}
  std::string args_prefix() const {return "--raw-row-source "+descriptor();}
};

struct Window {
  bf16_gradient::ReadSource<Source> source;
  state_rows::Geometry geometry;
  size_t first,count;
  std::vector<uint16_t> controls;
  std::vector<state_rows::SourceWindow> sources;

  Window(Source root,std::optional<state_field_view::View> read,state_rows::Geometry shape,size_t start,size_t length)
      :source(std::move(root),std::move(read)),geometry(shape),first(start),count(length) {
    if(source.values!=int64_t(geometry.values) || !count || count>32 || first>=geometry.tiles() || count>geometry.tiles()-first)
      throw std::invalid_argument("raw gradient row window differs from its bounded destination");
    controls.assign(32*state_rows::kControlWords,0);
    std::vector<bf16_gather::Copy> copies;
    for(size_t tile=0;tile<32;++tile) {
      auto* header=controls.data()+tile*state_rows::kControlWords;header[28]=4;
      std::fill(header+32,header+state_rows::kControlWords,uint16_t(0xffff));
      if(tile>=count)continue;
      std::array<std::optional<size_t>,state_rows::kValues> words{};
      for(size_t lane=0;lane<words.size();++lane)
        if(const auto logical=geometry.logical_index((first+tile)*state_rows::kValues+lane)) words[lane]=source.word(*logical);
      const auto gathered=bf16_gather::gather_words(words,source.bytes()/2);
      std::copy(gathered.indices.begin(),gathered.indices.end(),header+32);
      for(const auto& part:gathered.inputs)copies.push_back({part.source,(tile+1)*state_rows::kInputWords+part.target,part.values});
    }
    sources=bf16_gather::source_windows<state_rows::SourceWindow>(std::move(copies),source.bytes(),state_rows::kRegion);
  }
  parameter_pack::SourceView source_view(const state_rows::Phase& phase) const {
    if(const auto* p=std::get_if<state_rows::Gather>(&phase))return sources.at(p->window).view;
    return {0,32};
  }
  parameter_pack::SourceView target_view() const {
    const auto start=first*state_rows::kValues;
    return {start*2,std::min(count*state_rows::kValues,geometry.words-start)*2};
  }
  std::vector<state_rows::Phase> phases() const {
    std::vector<state_rows::Phase> result{state_rows::Initialize{}};
    for(size_t i=0;i<sources.size();++i)result.emplace_back(state_rows::Gather{i});
    result.emplace_back(state_rows::Finish{});return result;
  }
  std::string phase_name(const state_rows::Phase& phase) const {
    return std::holds_alternative<state_rows::Initialize>(phase)?"init":std::holds_alternative<state_rows::Gather>(phase)?"gather":"finish";
  }
  size_t phase_index(const state_rows::Phase& phase) const {
    const auto* p=std::get_if<state_rows::Gather>(&phase);return p?p->window:0;
  }
  std::string key(const state_rows::Phase& phase) const {
    const auto n=[](auto v){return std::to_string(v);};
    const auto descriptor=source.root.descriptor()+"|"+source.view_text(',')+"|"+n(geometry.batch)+","+
        n(geometry.channels)+","+n(geometry.height)+","+n(geometry.width)+","+n(geometry.read_rows);
    return "raw_rows_a"+parameter_matrix::compact_key(descriptor)+"_i"+n(first)+"_n"+n(count)+"_"+
        phase_name(phase)+n(phase_index(phase));
  }
  std::pair<std::string,std::string> stream(const state_rows::Phase& phase) const {
    return state_rows::reusable_stream(*this,phase,{count,target_view().bytes});
  }
  std::string args(const state_rows::Phase& phase) const {
    const auto n=[](auto v){return std::to_string(v);};
    return source.args_prefix()+" --raw-row-batch "+n(geometry.batch)+" --raw-row-channels "+n(geometry.channels)+
        " --raw-row-height "+n(geometry.height)+" --raw-row-width "+n(geometry.width)+" --raw-row-read-rows "+n(geometry.read_rows)+
        " --first "+n(first)+" --count "+n(count)+" --raw-row-phase "+phase_name(phase)+" --raw-row-window "+n(phase_index(phase));
  }
};
} // namespace raw_gradient_layout
