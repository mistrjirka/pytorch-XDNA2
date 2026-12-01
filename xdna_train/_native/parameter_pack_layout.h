#pragma once

#include "adam_layout.h"
#include "dense_linear.h"
#include "window_inputs.h"
#include "parameter_matrix.h"
#include <cstring>
#include <array>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace parameter_pack {
// One direct streaming pack run, in shim words (not BF16 elements). The
// consumer takes two 2304-byte pieces per half to stay below 1024 words.
// Existing 3x3/original packing uses a different, independently keyed ABI.
struct DensePackRun {
  int64_t count, source, source_repeat_stride, target, target_repeat_stride;
};
struct DensePackLayout {
  const dense_linear::Plan& plan;
  static constexpr int64_t kStateChunkWords = adam_layout::kInObj / 2;
  static constexpr int64_t kParamFieldWords = adam_layout::kChunk;
  static constexpr int64_t kObjectWords = adam_layout::kObj / 4;
  static constexpr int64_t kHalfWords = kObjectWords / 2;
  static constexpr int64_t kHalfPieceWords = kHalfWords / 2;

  // F scans ci chunks inside an output block. D scans ci (D output)
  // blocks inside a co chunk. The D kernel transposes the BF16 8x8 blocks
  // while packing; exponent groups cannot be transposed by an ND copy.
  int64_t line_extent() const { return plan.transpose() ? plan.blocks() : plan.chunks(); }
  int64_t lines() const { return plan.transpose() ? plan.chunks() : plan.blocks(); }
  int64_t source_stride(int64_t stripe) const {
    return source_stride(0,stripe);
  }
  int64_t source_stride(int64_t line,int64_t stripe) const {
    const auto co=line*(plan.transpose()?64:128);
    const auto width=dense_state_order::panel_live(co,plan.weight.o_padded,plan.weight.panel_channels());
    return adam_layout::layout_product(stripe, (plan.transpose()?2:1)*(width/16)*kStateChunkWords);
  }
  int64_t target_stride(int64_t stripe) const {
    return adam_layout::layout_product(adam_layout::layout_product(stripe, kObjectWords),
                                      plan.transpose() ? plan.objects_per_block() : 1);
  }
  DensePackRun run(int64_t line, int64_t first, int64_t half, int64_t stripe) const {
    if (line < 0 || line >= lines() || first < 0 || first >= line_extent() || stripe <= 0)
      throw std::invalid_argument("dense pack run outside coefficient grid");
    const int64_t block = plan.transpose() ? first : line;
    const int64_t reduction = plan.transpose() ? line : first;
    const int64_t chunk = plan.weight.p_chunk(plan.transpose(), block, reduction, half, 0);
    const int64_t src_stride = source_stride(line,stripe), dst_stride = target_stride(stripe);
    int64_t count = std::min(dense_linear::ceil_div(line_extent() - first, stripe), dense_linear::kTaskRepeats);
    if (std::max(src_stride, dst_stride) > dense_linear::kShimStrideWords) count = 1;
    const int64_t target_object = block * plan.objects_per_block() + reduction;
    return {count, chunk * kStateChunkWords + kParamFieldWords, count > 1 ? src_stride : 0,
            target_object * kObjectWords + half * kHalfWords, count > 1 ? dst_stride : 0};
  }
};

// Reference word-aligned coefficient permutation. The runtime performs
// the equivalent sample projection at fold/unfold, not this remap on P/G.
struct DenseMapSpan { int64_t source, target, words; };
struct DenseMapFrame {
  int64_t target_chunk;
  std::vector<DenseMapSpan> spans;
};
inline DenseMapFrame dense_map_frame(const dense_linear::CoefficientMap& map, int64_t chunk, bool gradient) {
  const auto& target = gradient ? map.state : map.consumer;
  if (chunk < 0 || chunk >= target.chunks) throw std::invalid_argument("dense map chunk out of bounds");
  const auto panel=target.panel_channels();
  const auto panel_chunks=panel/128*(target.k_padded/64)*8;
  const auto co_panel=chunk/panel_chunks*panel;
  const auto local=chunk%panel_chunks;
  const auto width=dense_state_order::panel_live(co_panel,target.o_padded,panel)/16;
  const auto co_first=co_panel+local%width/2*32;
  const auto ci_first=local/width*64+local%2*32;
  DenseMapFrame result{chunk, {}};
  for (int64_t lane = 0; lane < adam_layout::kChunk; lane += 2) {
    const auto co = co_first + lane / 64 % 4 * 8 + lane % 8;
    const auto ci = ci_first + lane / 256 * 8 + lane / 8 % 8;
    auto source = gradient ? map.gradient_cell(co, ci) : map.state_cell(co, ci);
    if (!source) continue;
    // Gradient is a private compact dW term, P is interleaved. The odd
    // final output channel shares a word with a guaranteed zero pad lane.
    const auto word = (gradient ? source->packed_element() : source->state_element(2)) / 2;
    const auto out = lane / 2;
    auto& spans = result.spans;
    if (!spans.empty() && spans.back().source + spans.back().words == word &&
        spans.back().target + spans.back().words == out) ++spans.back().words;
    else spans.push_back({word, out, 1});
  }
  return result;
}

struct Shape {
  int64_t cin, cout, kernel;
  bool valid() const {
    return cin > 0 && cout > 0 && cin <= (kernel == 1 ? 4096 : 2048) && cout <= 2048 && kernel > 0 && kernel <= 64 &&
        uint64_t(cin)*uint64_t(cout)*uint64_t(kernel)*uint64_t(kernel)<=uint64_t(INT32_MAX);
  }
  void validate() const {
    if (!valid()) throw std::invalid_argument("flat parameter geometry exceeds the integer contract");
  }
};
// Linear's [N,K] parameter and the convolution's [N,K,1,1] view describe
// the same ordered coefficients. Other rank changes need their own recipe.
template <class Size>
inline std::optional<Shape> original_shape(size_t dimensions, Size&& size) {
  if (dimensions != 2 && dimensions != 4) return std::nullopt;
  if (dimensions == 4 && size(2) != size(3)) return std::nullopt;
  const Shape shape{size(1), size(0), dimensions == 2 ? 1 : size(2)};
  return shape.valid() ? std::optional<Shape>{shape} : std::nullopt;
}
struct SourceView {
  size_t offset, bytes;
};
// Aligned P-field envelopes in the existing interleaved state, not logical
// tensor views. The holes still contain G/M/V and must never become pack data.
inline size_t parameter_word(int64_t ordinal) {
  if(ordinal<0) throw std::invalid_argument("negative parameter ordinal");
  return size_t(adam_layout::layout_sum(adam_layout::layout_product(ordinal/adam_layout::kChunk,adam_layout::kInObj),
      2*adam_layout::kChunk+ordinal%adam_layout::kChunk));
}
inline SourceView source_view(size_t first,size_t end) {
  if(end<=first || end>std::numeric_limits<size_t>::max()/2-31)
    throw std::invalid_argument("invalid parameter source envelope");
  const size_t base=first/32*32,limit=(end+31)/32*32;
  const size_t bytes=(limit-base)*2;
  if(bytes>=(size_t(1)<<28)) throw std::invalid_argument("parameter window exceeds its bounded source view");
  return {base*2,bytes};
}
inline std::array<int32_t,16> original_control(int64_t cin,int64_t cout,int64_t kernel,bool transpose,int64_t tile) {
  const int64_t kvalues=transpose?cout:cin;
  const int64_t ktiles=(kvalues+15)/16;
  const int64_t n=tile/ktiles*8,k=tile%ktiles*16;
  const int64_t co=transpose?k:n,ci=transpose?n:k;
  const int64_t cotile=transpose?16:8,citile=transpose?8:16;
  const int64_t taps=kernel*kernel;
  const int64_t row_words=((std::min(citile,cin-ci)*taps+30)/16)*16;
  return {int32_t(cin),int32_t(cout),int32_t(kernel),int32_t(transpose),
          int32_t(co),int32_t(ci),int32_t(cotile),int32_t(citile),0,int32_t(taps),
          int32_t(row_words),0,8,16,0,0};
}
struct Layout {
  Shape shape;
  bool transpose;
  int64_t slot, stride2, objects, blocks, tiles;
  size_t packed_offset, result_bytes, headers_bytes;
  parameter_matrix::Projection projection=parameter_matrix::Original{};
  std::vector<std::array<uint16_t,128>> gathered;
  parameter_matrix::StateOrder state_order=parameter_matrix::StateOrder::Flat;
  std::vector<std::pair<size_t,size_t>> source_bounds;
  SourceView source_view(int64_t first,int64_t count) const {
    validate_window(first,count);
    size_t begin=std::numeric_limits<size_t>::max(),end=0;
    for(int64_t tile=first;tile<first+count;++tile) {
      size_t low,high;
      if(parameter_matrix::mapped(projection)) {
        const auto& bounds=source_bounds.at(size_t(tile));
        low=bounds.first;high=bounds.second;
      } else {
        const auto h=header(tile);
        const int64_t co=h[4],ci=h[5],nc=std::min<int64_t>(h[6],shape.cout-co),ni=std::min<int64_t>(h[7],shape.cin-ci);
        const int64_t taps=shape.kernel*shape.kernel;
        const int64_t ordinal=(co*shape.cin+ci)*taps;
        const int64_t limit=((co+nc-1)*shape.cin+ci+ni)*taps;
        low=parameter_word(ordinal/16*16);
        high=parameter_word((limit+15)/16*16-1)+1;
      }
      begin=std::min(begin,low);end=std::max(end,high);
    }
    return parameter_pack::source_view(begin,end);
  }
  size_t control_bytes() const { return parameter_matrix::mapped(projection)?320:64; }
  int phase_views() const {
    if(std::holds_alternative<parameter_matrix::FourReverse>(projection)) return 4;
    return !parameter_matrix::mapped(projection) && transpose && stride2?4:1;
  }
  size_t phase_offset(int phase,const std::array<int64_t,4>& taps) const {
    if(phase<0 || phase>=phase_views()) throw std::invalid_argument("packed matrix phase is out of bounds");
    if(const auto* reverse=std::get_if<parameter_matrix::FourReverse>(&projection))
      return size_t(phase*(window_inputs::padded_channels(shape.cout)/64*5+(reverse->bias?1:0)))*adam_layout::kObj;
    return phase_views()==4?size_t(adam_layout::s2_dx_base(window_inputs::padded_channels(shape.cout)/64,stride2,phase,taps))*adam_layout::kObj:0;
  }
  std::string map_key() const {
    if(const auto* pixels=std::get_if<parameter_matrix::PixelColumns>(&projection))
      return "_mpixels_r"+std::to_string(pixels->columns.channels())+"_v"+std::to_string(pixels->columns.pixels());
    if(const auto* groups=std::get_if<parameter_matrix::ChannelGroups>(&projection))
      return "_mchannels_r1_v0_a"+parameter_matrix::group_key(*groups);
    if(const auto* reverse=std::get_if<parameter_matrix::FourReverse>(&projection))
      return std::string("_mfour_r1_v0")+(reverse->bias?"_j1":"");
    if(std::holds_alternative<parameter_matrix::FourForward>(projection)) return "_mfour_r1_v0";
    if(std::holds_alternative<parameter_matrix::Columns>(projection)) return "_mcolumns_r1_v0";
    if(const auto* stem=std::get_if<parameter_matrix::Stem>(&projection))
      return "_mstem_r"+std::to_string(stem->stride)+"_v"+std::to_string(stem->padding);
    return {};
  }
  std::string map_args() const {
    if(const auto* pixels=std::get_if<parameter_matrix::PixelColumns>(&projection))
      return " --projection pixels --pixel-channels "+std::to_string(pixels->columns.channels())+
             " --pixels "+std::to_string(pixels->columns.pixels());
    if(const auto* groups=std::get_if<parameter_matrix::ChannelGroups>(&projection))
      return " --projection channels --part-channels "+parameter_matrix::group_arguments(*groups);
    if(const auto* reverse=std::get_if<parameter_matrix::FourReverse>(&projection))
      return std::string(" --projection four")+(reverse->bias?" --reverse-bias 1":"");
    if(std::holds_alternative<parameter_matrix::FourForward>(projection)) return " --projection four";
    if(std::holds_alternative<parameter_matrix::Columns>(projection)) return " --projection columns";
    if(const auto* stem=std::get_if<parameter_matrix::Stem>(&projection))
      return " --projection stem --stride "+std::to_string(stem->stride)+" --padding "+std::to_string(stem->padding);
    return {};
  }
  static constexpr size_t scratch_bytes = 33 * adam_layout::kInObj * 2;

  std::string key(int64_t first, int64_t count) const {
    validate_window(first,count);
    const auto n=[](int64_t v){return std::to_string(v);};
    return "c"+n(shape.cin)+"_o"+n(shape.cout)+"_k"+n(shape.kernel)+"_t"+n(transpose)+
           "_b"+n(first)+"_n"+n(count)+"_s"+n(slot)+"_p"+n(stride2)+map_key()+
           (state_order==parameter_matrix::StateOrder::Tiled?"_q1":"");
  }
  std::string args(int64_t first,int64_t count) const {
    validate_window(first,count);
    const auto n=[](int64_t v){return std::to_string(v);};
    return "--cin "+n(shape.cin)+" --cout "+n(shape.cout)+" --kernel "+n(shape.kernel)+
           " --transpose "+n(transpose)+" --first "+n(first)+" --count "+n(count)+
           " --objects 1 --slot "+n(slot)+" --stride2 "+n(stride2)+map_args()+
           (state_order==parameter_matrix::StateOrder::Tiled?" --state-order 1":"");
  }
  void validate_window(int64_t first,int64_t count) const {
    if(first<0 || first>=tiles || count<=0 || count>32 || count>tiles-first)
      throw std::invalid_argument("flat packing window is outside its tiles");
  }
  std::array<int32_t,16> header(int64_t tile) const {
    if(tile<0 || tile>=tiles) throw std::invalid_argument("flat packing header is outside its tiles");
    if(parameter_matrix::mapped(projection))
      return {int32_t(shape.cin*shape.cout*shape.kernel*shape.kernel),0,0,0,0,0,0,0,0,1,0,0,16,8,1,0};
    return original_control(shape.cin,shape.cout,shape.kernel,transpose,tile);
  }
  void write_control(uint8_t* target,int64_t tile) const {
    auto h=header(std::min(tile,tiles-1));
    if(tile>=tiles && !parameter_matrix::mapped(projection)) h[4]=int32_t(shape.cout);
    std::memcpy(target,h.data(),64);
    if(parameter_matrix::mapped(projection)) {
      std::array<uint16_t,128> empty;
      empty.fill(0xffff);
      const auto& indices=tile<tiles?gathered.at(size_t(tile)):empty;
      std::memcpy(target+64,indices.data(),256);
    }
  }
};
inline Layout gathered_layout(Shape shape,bool transpose,int64_t slot,int64_t stride2,parameter_matrix::Projection projection,
    parameter_matrix::StateOrder order=parameter_matrix::StateOrder::Flat) {
  shape.validate();
  if(slot!=9 && slot!=10) throw std::invalid_argument("invalid mapped weight object slot");
  const int64_t physical=parameter_matrix::channels(shape.cin,shape.kernel,projection);
  const int64_t n=transpose?physical:shape.cout,k=transpose?shape.cout:physical;
  const bool groups=std::holds_alternative<parameter_matrix::ChannelGroups>(projection);
  const int64_t chunks=groups && !transpose?k/64:window_inputs::padded_channels(k)/64;
  const bool columns=std::holds_alternative<parameter_matrix::Columns>(projection);
  const bool pointwise=columns || std::holds_alternative<parameter_matrix::PixelColumns>(projection) || (groups && shape.kernel==1);
  parameter_matrix::state_ordinal(shape.cin,shape.cout,shape.kernel,0,order);
  const auto* forward=std::get_if<parameter_matrix::FourForward>(&projection);
  const auto* reverse=std::get_if<parameter_matrix::FourReverse>(&projection);
  if((forward && (transpose || stride2!=(1|(forward->prologue?2:0)|(forward->bias?4:0)))) ||
     (reverse && (!transpose || stride2!=1 || slot!=10)) || (!forward && !reverse && stride2))
    throw std::invalid_argument("coefficient map and consumer phase mode differ");
  const int64_t objects=reverse?4*(chunks*5+(reverse->bias?1:0))+13:
      forward?4*chunks*(4+int64_t(forward->prologue))+(forward->bias?4+int64_t(forward->prologue):0)+2:
      chunks*(transpose?slot:pointwise?2:10)+(transpose?13:4);
  const int64_t bytes=adam_layout::layout_product(adam_layout::layout_product((n+127)/128,objects),adam_layout::kObj);
  const size_t prefix=32*144;
  if(uint64_t(bytes)+prefix>=1u<<28)
    throw std::invalid_argument("mapped packing needs a bounded output buffer below256MiB");
  std::vector<std::array<uint16_t,128>> maps;
  std::vector<std::pair<size_t,size_t>> sources;
  for(int phase=0;phase<(forward || reverse?4:1);++phase)
    for(int64_t ch=0;ch<chunks;++ch)
      for(int64_t ordinal=0;ordinal<(forward || reverse?4:pointwise?1:9);++ordinal)
        for(int64_t first_n=0;first_n<n;first_n+=16)
          for(int64_t first_k=0;first_k<64;first_k+=8) {
          const int64_t tap=forward?((phase/2==0?1:0)+ordinal/2)*3+(phase%2==0?1:0)+ordinal%2:
                            reverse?(ordinal/2)*3+ordinal%2:pointwise && !columns?4:ordinal;
          std::array<uint16_t,128> indices;
          indices.fill(0xffff);
          std::vector<int64_t> lines;
          for(int64_t l=0;l<8;++l)
            for(int64_t j=0;j<16;++j) {
              const auto index=parameter_matrix::source_index(shape.cin,shape.cout,shape.kernel,projection,
                  transpose,first_n+j,ch*64+first_k+l,tap,phase);
              if(!index) continue;
              const int64_t source=parameter_matrix::state_ordinal(shape.cin,shape.cout,shape.kernel,*index,order);
              const int64_t first=source/16*16;
              const auto found=std::find(lines.begin(),lines.end(),first);
              const size_t position=size_t(found-lines.begin());
              if(found==lines.end()) lines.push_back(first);
              indices[size_t(l*16+j)]=uint16_t(position*16+source%16);
            }
          if(!lines.empty()) {
            maps.push_back(indices);
            const auto bounds=std::minmax_element(lines.begin(),lines.end());
            sources.emplace_back(parameter_word(*bounds.first),parameter_word(*bounds.second+15)+1);
          }
        }
  if(maps.empty()) throw std::invalid_argument("mapped parameter has no consumer coefficients");
  const int64_t tiles=int64_t(maps.size());
  return {shape,transpose,slot,stride2,objects,(n+127)/128,tiles,prefix,prefix+size_t(bytes),
          size_t((tiles+31)/32*32*320),std::move(projection),std::move(maps),order,std::move(sources)};
}
inline Layout layout(Shape shape,bool transpose,int64_t slot,int64_t stride2,
                     const std::array<int64_t,4>& taps,parameter_matrix::Projection projection=parameter_matrix::Original{},
                     parameter_matrix::StateOrder order=parameter_matrix::StateOrder::Flat) {
  if(parameter_matrix::mapped(projection)) {
    return gathered_layout(shape,transpose,slot,stride2,std::move(projection),order);
  }
  if(order!=parameter_matrix::StateOrder::Flat) throw std::invalid_argument("tiled P requires a mapped packing recipe");
  shape.validate();
  if(shape.kernel>4)
    throw std::invalid_argument("original flat packing has at most16 taps per coefficient frame");
  if((slot!=9 && slot!=10) || stride2<0 || stride2>65 || (stride2 && shape.kernel!=1 && shape.kernel!=3) ||
     (transpose && shape.kernel==1 && stride2) ||
     (!transpose && stride2!=0 && stride2!=1 && stride2!=3 && stride2!=5 && stride2!=7))
    throw std::invalid_argument("invalid flat weight object mode");
  const int64_t n=transpose?shape.cin:shape.cout,k=transpose?shape.cout:shape.cin;
  const int64_t chunks=window_inputs::padded_channels(k)/64;
  int64_t objects;
  if(shape.kernel==3 && stride2)
    objects=transpose?adam_layout::s2_dx_base(chunks,stride2,4,taps)+13:
                      adam_layout::s2_fwd_objects(chunks,stride2,taps)+2;
  else {
    const bool pro=transpose?slot==10:!stride2 || (stride2&2);
    const int64_t per=shape.kernel==1 || shape.kernel==3 ? (transpose?slot:shape.kernel==3?10:1+int64_t(pro))
                                                       : shape.kernel*shape.kernel+int64_t(pro);
    objects=adam_layout::layout_product(chunks,per)+(transpose?13:4);
  }
  const int64_t tiles=adam_layout::layout_product((n+7)/8,(k+15)/16);
  const int64_t packet=shape.kernel*shape.kernel*16*9;
  const size_t prefix=size_t((32*packet+63)/64*64);
  const int64_t bytes=adam_layout::layout_product(adam_layout::layout_product((n+127)/128,objects),adam_layout::kObj);
  if(uint64_t(bytes)+prefix>=1u<<28)
    throw std::invalid_argument("flat packing needs a bounded output buffer below256MiB");
  return {shape,transpose,slot,stride2,objects,(n+127)/128,tiles,prefix,prefix+size_t(bytes),
          size_t((tiles+31)/32*32*64)};
}
// A vector is a Cin1 matrix, but only its sparse objects are exported.
// One128-channel window writes declared consumer regions of argument2;
// region0 stages compact records and argument4 keeps private completion.
struct Bias {
  int64_t values, targets=1, objects=1, slot=0;
  static constexpr size_t control_bytes=64, result_bytes=32*16*9;
  static constexpr size_t scratch_bytes=Layout::scratch_bytes;
  void validate() const {
    if(values<=0 || values>(int64_t(1)<<16) || targets<=0 || targets>4 || objects<=0 || objects>16 || slot<0 || slot>=objects)
      throw std::invalid_argument("invalid bias consumer geometry");
  }
  int64_t tiles() const { return (values+7)/8; }
  int64_t blocks() const { return (values+127)/128; }
  void validate_window(int64_t first,int64_t count) const {
    validate();
    if(first<0 || first%16 || first>=tiles() || count<=0 || count>16 || count>tiles()-first)
      throw std::invalid_argument("bias window exceeds one consumer object");
  }
  std::string key(int64_t first,int64_t count) const {
    validate_window(first,count);
    return "bias_v"+std::to_string(values)+"_t"+std::to_string(targets)+"_o"+std::to_string(objects)+
           "_s"+std::to_string(slot)+"_b"+std::to_string(first)+"_n"+std::to_string(count);
  }
  std::string args(int64_t first,int64_t count) const {
    validate_window(first,count);
    return "--bias-values "+std::to_string(values)+" --bias-targets "+std::to_string(targets)+
           " --bias-objects "+std::to_string(objects)+" --bias-slot "+std::to_string(slot)+
           " --first "+std::to_string(first)+" --count "+std::to_string(count);
  }
  SourceView source_view(int64_t first,int64_t count) const {
    validate_window(first,count);
    const int64_t end=std::min(values,(first+count)*8);
    return parameter_pack::source_view(parameter_word(first*8),parameter_word((end+15)/16*16-1)+1);
  }
  void write_controls(uint8_t* target,int64_t first,int64_t count) const {
    validate_window(first,count);
    const int64_t local_values=std::min<int64_t>(128,values-first*8);
    for(int64_t i=0;i<32;++i) {
      auto h=original_control(1,local_values,1,false,std::min(i,(local_values+7)/8-1));
      if(i>=count) h[4]=int32_t(local_values);
      std::memcpy(target+size_t(i)*control_bytes,h.data(),control_bytes);
    }
  }
  size_t headers_bytes() const { validate(); return size_t(blocks())*32*control_bytes; }
};
// A rank-1 parameter as an exact FP32 field of consumer objects
// (parameter_pack.py ParameterField). Block b's values go to every target
// object of that block at packed_offset() + (target * blocks + b) * kObj + offset.
struct Field {
  int64_t values, width, targets, offset;
  static constexpr size_t control_bytes = 64;
  static constexpr size_t scratch_bytes = 33 * adam_layout::kInObj * 2;

  void validate() const {
    if (values <= 0 || values > (int64_t(1) << 16) || (width != 64 && width != 128) || targets <= 0 || targets > 32 ||
        offset < 0 || offset % 64 || offset + 4 * width > adam_layout::kObj || result_bytes() >= (size_t(1) << 28))
      throw std::invalid_argument("invalid coefficient field geometry");
  }
  int64_t blocks() const { return (values + width - 1) / width; }
  int64_t block_values(int64_t block) const { return std::min(width, values - block * width); }
  size_t packed_offset() const { return size_t((32 * 4 * width + 63) / 64 * 64); }
  size_t result_bytes() const { return packed_offset() + size_t(blocks() * targets) * adam_layout::kObj; }
  size_t object_offset(int64_t target, int64_t block) const {
    if (target < 0 || target >= targets || block < 0 || block >= blocks())
      throw std::invalid_argument("coefficient object is outside its field");
    return packed_offset() + size_t(target * blocks() + block) * adam_layout::kObj;
  }
  void validate_window(int64_t first, int64_t count) const {
    if (first < 0 || first % 32 || first >= blocks() || count <= 0 || count > 32 || count > blocks() - first)
      throw std::invalid_argument("coefficient field window is outside its blocks");
  }
  std::string key(int64_t first, int64_t count) const {
    validate_window(first, count);
    const auto n = [](int64_t v) { return std::to_string(v); };
    return "field_v" + n(values) + "_w" + n(width) + "_t" + n(targets) + "_f" + n(offset) + "_b" + n(first) + "_n" + n(count);
  }
  std::string args(int64_t first, int64_t count) const {
    validate_window(first, count);
    const auto n = [](int64_t v) { return std::to_string(v); };
    return "--field-values " + n(values) + " --field-width " + n(width) + " --field-targets " + n(targets) +
           " --field-offset " + n(offset) + " --first " + n(first) + " --count " + n(count);
  }
  SourceView source_view(int64_t first, int64_t count) const {
    validate_window(first, count);
    // Odd tails read one more lane of the same chunk (word-sized transfers).
    const int64_t last = std::min(values, (first + count) * width);
    return parameter_pack::source_view(parameter_word(first * width), parameter_word(last + (last & 1) - 1) + 1);
  }
  // Control slot of block `block`; blocks past the field write zeros only.
  void write_control(uint8_t* target, int64_t block) const {
    std::array<int32_t, 16> h{};
    h[0] = int32_t(block < blocks() ? block_values(block) : 0);
    h[1] = int32_t(width);
    h[14] = 2;
    std::memcpy(target, h.data(), control_bytes);
  }
  size_t headers_bytes() const { return size_t((blocks() + 31) / 32 * 32) * control_bytes; }
};
// G shares S with P/M/V, so widened blocks must skip the state-field holes.
// The core keeps the existing exact field-widening mode and control packet.
struct GradientField {
  int64_t values;
  static constexpr uint64_t destination_region = uint64_t(1) << 28;
  Field field() const { return {values,128,1,0}; }
  void validate() const { field().validate(); }
  int64_t blocks() const { return field().blocks(); }
  size_t staging_bytes() const { return field().packed_offset(); }
  size_t destination_bytes() const {
    validate();
    return size_t((values+adam_layout::kChunk-1)/adam_layout::kChunk)*adam_layout::kInObj*2;
  }
  size_t destination_offset(int64_t block) const {
    validate();
    if(block<0 || block>=blocks()) throw std::invalid_argument("gradient block is outside its field");
    const int64_t first=block*128;
    return size_t(first/adam_layout::kChunk)*adam_layout::kInObj*2+size_t(first%adam_layout::kChunk)*4;
  }
  std::string key(int64_t first,int64_t count) const {
    validate();
    field().validate_window(first,count);
    return "gradient_v"+std::to_string(values)+"_b"+std::to_string(first)+"_n"+std::to_string(count);
  }
  std::string args(int64_t first,int64_t count) const {
    validate();
    field().validate_window(first,count);
    return "--gradient-values "+std::to_string(values)+" --first "+std::to_string(first)+" --count "+std::to_string(count);
  }
};
}  // namespace parameter_pack
