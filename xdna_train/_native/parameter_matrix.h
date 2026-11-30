#pragma once

#include "conv_input_geometry.h"
#include "window_inputs.h"
#include "pixel_columns.h"
#include <optional>
#include <variant>
#include <vector>
#include <iomanip>
#include <sstream>

namespace parameter_matrix {
struct Original {};
struct Columns {};
struct Stem {
  int64_t stride, padding;
};
struct FourForward { bool prologue, bias; };
struct FourReverse { bool bias=false; };
struct ChannelGroups { std::vector<int64_t> channels; };
struct PixelColumns { pixel_columns::Layout columns; };
using Projection=std::variant<Original,Columns,Stem,FourForward,FourReverse,ChannelGroups,PixelColumns>;
enum class StateOrder { Flat, Tiled };

inline std::string group_arguments(const ChannelGroups& groups) {
  std::string result;
  for(const auto count:groups.channels) {
    if(!result.empty()) result+='x';
    result+=std::to_string(count);
  }
  return result;
}
inline std::string compact_key(const std::string& arguments) {
  // Stable128-bit cache fingerprint, not an authentication digest. Callers
  // retain the checked full arguments for replay and collision validation.
  uint64_t a=14695981039346656037ull,b=7809847782465536322ull;
  for(const unsigned char ch:arguments) {
    a=(a^ch)*1099511628211ull;
    b=(b^ch)*14029467366897019727ull;
  }
  std::ostringstream out;
  out<<std::hex<<std::setfill('0')<<std::setw(16)<<a<<std::setw(16)<<b;
  return out.str();
}
inline std::string group_key(const ChannelGroups& groups) {
  return compact_key(group_arguments(groups));
}

inline int64_t grouped_channels(int64_t cin,const ChannelGroups& groups) {
  int64_t logical=0,physical=0;
  if(cin<=0 || cin>2048 || groups.channels.empty()) throw std::invalid_argument("composite weights need bounded channel groups");
  for(const auto count:groups.channels) {
    if(count<=0 || count>cin-logical) throw std::invalid_argument("composite channels differ from original weights");
    logical+=count;
    physical+=window_inputs::padded_channels(count);
  }
  if(logical!=cin) throw std::invalid_argument("composite channels differ from original weights");
  return physical;
}
inline bool canonical_groups(int64_t cin,const ChannelGroups& groups) {
  const auto physical=grouped_channels(cin,groups);
  int64_t original=0,consumer=0;
  for(const auto count:groups.channels) {
    if(original!=consumer) return false;
    original+=count;
    consumer+=window_inputs::padded_channels(count);
  }
  return physical==window_inputs::padded_channels(cin);
}
// The same logical coefficient can live in flat NCHW or native tiled P.
// Both use1024-value P fields, so only their value ordinals differ.
inline int64_t state_ordinal(int64_t cin,int64_t cout,int64_t kernel,int64_t index,StateOrder order) {
  if(order==StateOrder::Flat) return index;
  if(kernel!=3 || cin%128 || cout%128 || cin<=0 || cout<=0)
    throw std::invalid_argument("tiled P requires native128-channel3x3 state");
  const int64_t co=index/(cin*9),ci=index/9%cin,tap=index%9;
  const int64_t pair=co/128*(cin/64)+ci/64;
  const int64_t chunk=(pair*9+tap)*8+(co%128/32)*2+ci%64/32;
  const int64_t lane=(ci%32/8)*256+(co%32/8)*64+(ci%8)*8+co%8;
  return chunk*1024+lane;
}

// Inverse value order for a consumer that reads logical rows but writes S.
inline int64_t logical_index(int64_t cin,int64_t cout,int64_t kernel,int64_t ordinal,StateOrder order) {
  const auto values=conv_input_geometry::channel_product(conv_input_geometry::channel_product(cin,cout),
                                                       conv_input_geometry::channel_product(kernel,kernel));
  if(ordinal<0 || ordinal>=values) throw std::invalid_argument("state ordinal is outside its parameter");
  if(order==StateOrder::Flat) return ordinal;
  if(kernel!=3 || cin%128 || cout%128)
    throw std::invalid_argument("tiled state requires native128-channel3x3 values");
  const int64_t chunk=ordinal/1024,lane=ordinal%1024,pair=chunk/72;
  const int64_t co=pair/(cin/64)*128+(chunk%8/2)*32+(lane/64%4)*8+lane%8;
  const int64_t ci=pair%(cin/64)*64+(chunk%2)*32+(lane/256)*8+lane/8%8;
  return (co*cin+ci)*9+chunk/8%9;
}

inline bool same(const Projection& a,const Projection& b) {
  if(a.index()!=b.index()) return false;
  if(const auto* pixels=std::get_if<PixelColumns>(&a)) return pixels->columns.same(std::get<PixelColumns>(b).columns);
  if(const auto* groups=std::get_if<ChannelGroups>(&a)) return groups->channels==std::get<ChannelGroups>(b).channels;
  if(const auto* f=std::get_if<FourForward>(&a))
    return f->prologue==std::get<FourForward>(b).prologue && f->bias==std::get<FourForward>(b).bias;
  if(const auto* r=std::get_if<FourReverse>(&a)) return r->bias==std::get<FourReverse>(b).bias;
  const auto* stem=std::get_if<Stem>(&a);
  return !stem || (stem->stride==std::get<Stem>(b).stride && stem->padding==std::get<Stem>(b).padding);
}
inline bool mapped(const Projection& projection) {
  return !std::holds_alternative<Original>(projection);
}
inline bool transposed(const Projection& projection,bool dx) {
  if(std::holds_alternative<FourForward>(projection)) return false;
  if(std::holds_alternative<FourReverse>(projection)) return true;
  return dx;
}
inline int64_t channels(int64_t cin,int64_t kernel,const Projection& projection) {
  if(const auto* pixels=std::get_if<PixelColumns>(&projection)) {
    if(kernel!=1 || pixels->columns.logical_columns()!=cin)
      throw std::invalid_argument("pixel coefficients differ from the original dense matrix");
    return pixels->columns.physical_columns();
  }
  if((std::holds_alternative<FourForward>(projection) || std::holds_alternative<FourReverse>(projection)) && kernel!=4)
    throw std::invalid_argument("four-phase coefficient map requires4x4 weights");
  if(const auto* groups=std::get_if<ChannelGroups>(&projection)) {
    if(kernel!=1 && kernel!=3) throw std::invalid_argument("composite coefficients require1x1 or3x3 weights");
    return grouped_channels(cin,*groups);
  }
  if(std::holds_alternative<Columns>(projection)) return conv_input_geometry::channel_product(cin,kernel*kernel);
  if(const auto* stem=std::get_if<Stem>(&projection)) {
    if(conv_input_geometry::stem_shift(kernel,stem->stride,stem->padding,cin).channels>64)
      throw std::invalid_argument("packed stem matrix exceeds64 channels");
    return 64;
  }
  return cin;
}
// Original-weight coordinates, not offsets into an already quantized matrix.
// A missing coordinate is an explicit padded zero in the consumer's group.
inline std::optional<int64_t> source_index(int64_t cin,int64_t cout,int64_t kernel,
    const Projection& projection,bool transpose,int64_t n,int64_t k,int64_t tap,int phase=0) {
  const auto physical=channels(cin,kernel,projection);
  if(n<0 || k<0 || n>=(transpose?physical:cout) || k>=(transpose?cout:physical)) return std::nullopt;
  if(const auto* pixels=std::get_if<PixelColumns>(&projection)) {
    if(tap!=4) return std::nullopt;
    const int64_t co=transpose?k:n, column=transpose?n:k;
    const auto original=pixels->columns.original_column(column);
    return original?std::optional<int64_t>{co*cin+*original}:std::nullopt;
  }
  if(const auto* groups=std::get_if<ChannelGroups>(&projection)) {
    const int64_t co=transpose?k:n,c=transpose?n:k,t=transpose?8-tap:tap;
    if(tap<0 || tap>=9 || (kernel==1 && t!=4)) return std::nullopt;
    int64_t original=0,consumer=0;
    for(const auto count:groups->channels) {
      const int64_t next=consumer+window_inputs::padded_channels(count);
      if(c<next) {
        if(c-consumer>=count) return std::nullopt;
        return (co*cin+original+c-consumer)*kernel*kernel+(kernel==1?0:t);
      }
      original+=count;
      consumer=next;
    }
    return std::nullopt;
  }
  if(std::holds_alternative<Columns>(projection)) return transpose?k*cin*kernel*kernel+n:n*cin*kernel*kernel+k;
  if(const auto* stem=std::get_if<Stem>(&projection)) {
    const auto geometry=conv_input_geometry::stem_shift(kernel,stem->stride,stem->padding,cin);
    const int64_t co=transpose?k:n,c=transpose?n:k;
    if(c>=geometry.channels) return std::nullopt;
    const int64_t group=c/cin,ci=c%cin;
    const int64_t shifted=group/(stem->stride*stem->stride),phase=group%(stem->stride*stem->stride);
    const int64_t gy=shifted/geometry.groups,gx=shifted%geometry.groups;
    const int64_t a=phase/stem->stride,b=phase%stem->stride,t=transpose?8-tap:tap;
    const int64_t ky=stem->stride*(t/3+geometry.first+3*gy)+a+stem->padding;
    const int64_t kx=stem->stride*(t%3+geometry.first+3*gx)+b+stem->padding;
    if(ky<0 || ky>=kernel || kx<0 || kx>=kernel) return std::nullopt;
    return ((co*cin+ci)*kernel+ky)*kernel+kx;
  }
  if(std::holds_alternative<FourForward>(projection) || std::holds_alternative<FourReverse>(projection)) {
    if(phase<0 || phase>=4 || tap<0 || tap>=9)
      throw std::invalid_argument("invalid four-phase coefficient coordinate");
    const int64_t a=phase/2,b=phase%2,ty=tap/3,tx=tap%3;
    const int64_t co=transpose?k:n,ci=transpose?n:k;
    const int64_t ky=transpose?3-a-2*ty:2*ty-1+a,kx=transpose?3-b-2*tx:2*tx-1+b;
    if(ky<0 || ky>=kernel || kx<0 || kx>=kernel) return std::nullopt;
    return ((co*cin+ci)*kernel+ky)*kernel+kx;
  }
  throw std::invalid_argument("original matrix has no gathered coefficient map");
}
}  // namespace parameter_matrix
