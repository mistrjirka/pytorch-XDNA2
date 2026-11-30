#pragma once
#include "window_inputs.h"
#include "adam_layout.h"
#include "parameter_matrix.h"
#include "dw_stream.h"

namespace row_copy {
struct Rectangle {int64_t source,target,width,count,source_step,target_step;};
struct Axis {int64_t count,source_step,target_step;};
struct Pattern {
  int64_t source,target;
  // Word axis first, then progressively slower axes; transport reverses these.
  std::array<Axis,4> axes{};
  size_t rank=1;
  bool same_shape(const Pattern& other)const {
    if(rank!=other.rank)return false;
    for(size_t i=0;i<rank;++i) {
      const auto& a=axes[i];const auto& b=other.axes[i];
      if(a.count!=b.count || a.source_step!=b.source_step || a.target_step!=b.target_step)return false;
    }
    return true;
  }
};
inline std::vector<Pattern> merge_patterns(const std::vector<Rectangle>& rectangles) {
  std::vector<Pattern> patterns;
  patterns.reserve(rectangles.size());
  for(const auto& r:rectangles) {
    Pattern p{r.source,r.target};
    p.axes[0]={r.width/4,4,4};
    if(r.count>1) {
      if(r.source_step==r.width && r.target_step==r.width)p.axes[0].count*=r.count;
      else p.axes[p.rank++]={r.count,r.source_step,r.target_step};
    }
    patterns.push_back(p);
  }
  // A pass adds only one axis to each run. A subsequent pass can then
  // recognize batches of equally shaped runs without changing copy order.
  for(size_t pass=0;pass<4 && patterns.size()>1;++pass) {
    size_t out=0;
    for(size_t first=0;first<patterns.size();) {
      auto p=patterns[first++];
      if(first<patterns.size() && p.same_shape(patterns[first])) {
        const auto ds=patterns[first].source-p.source,dt=patterns[first].target-p.target;
        // Adjacent contiguous spans can extend the word axis instead of
        // spending an iteration axis. Repeated/descending addresses stay BDs.
        const bool adjacent=p.rank==1 && ds==4*p.axes[0].count && dt==ds;
        if(ds>0 && dt>0 && (p.rank<p.axes.size() || adjacent)) {
          const auto start=first-1;
          do { ++first; }
          while(first<patterns.size() && p.same_shape(patterns[first]) &&
                patterns[first].source-patterns[first-1].source==ds &&
                patterns[first].target-patterns[first-1].target==dt);
          const auto count=int64_t(first-start);
          if(adjacent)p.axes[0].count*=count;
          else p.axes[p.rank++]={count,ds,dt};
        }
      }
      patterns[out++]=p;
    }
    if(out==patterns.size())break;
    patterns.resize(out);
  }
  return patterns;
}
struct Plan {
  size_t source_bytes,target_bytes;
  std::vector<Rectangle> copies;
  void add(int64_t source,int64_t target,int64_t width,int64_t count,int64_t source_step,int64_t target_step) {
    if(count<=0)return;
    using adam_layout::layout_sum;using adam_layout::layout_product;
    if(source<0 || target<0 || width<=0 || source_step<width || target_step<width ||
        (source|target|width|source_step|target_step)%4 ||
        uint64_t(layout_sum(layout_sum(source,layout_product(count-1,source_step)),width))>source_bytes ||
        uint64_t(layout_sum(layout_sum(target,layout_product(count-1,target_step)),width))>target_bytes)
      throw std::invalid_argument("row copy exceeds its physical allocation");
    copies.push_back({source,target,width,count,source_step,target_step});
  }
  // Envelope is legal only when the caller owns any prefix/suffix BF16
  // lanes on BOTH buffers and permits copying those lanes as well.
  void add_owned_envelope(int64_t source,int64_t target,int64_t width,int64_t count,
                          int64_t source_step,int64_t target_step) {
    if(count<=0)return;
    if(source<0 || target<0 || width<=0 || width%2 || (source|target)%2 || source%4!=target%4)
      throw std::invalid_argument("BF16 copy requires a halfword-preserving NPU lane copy");
    const auto prefix=source%4;
    auto bytes=adam_layout::layout_sum(width,prefix);
    bytes=adam_layout::layout_sum(bytes,bytes%4);
    add(source-prefix,target-prefix,bytes,count,count==1?bytes:source_step,count==1?bytes:target_step);
  }
  void append(const Plan& part) {
    if(source_bytes!=part.source_bytes || target_bytes!=part.target_bytes || this==&part)
      throw std::invalid_argument("tensor copy parts must refer to the same physical allocations");
    copies.insert(copies.end(),part.copies.begin(),part.copies.end());
  }
  std::vector<Pattern> patterns()const{return merge_patterns(copies);}
  std::string window_description()const {
    if(copies.empty() || !source_bytes || !target_bytes || std::max(source_bytes,target_bytes)>(size_t(1)<<28))
      throw std::invalid_argument("row copy needs bounded physical rectangles");
    return std::to_string(source_bytes)+","+std::to_string(target_bytes);
  }
  std::string description()const {
    const auto n=[](auto v){return std::to_string(v);};
    auto result=window_description();
    for(const auto& p:copies)result+="x"+n(p.source)+","+n(p.target)+","+n(p.width)+","+n(p.count)+","+n(p.source_step)+","+n(p.target_step);
    return result;
  }
  std::string copy_description()const {
    const auto n=[](auto v){return std::to_string(v);};
    auto result=window_description();
    for(const auto& p:patterns()) {
      result+="xp"+n(p.source)+","+n(p.target);
      for(size_t i=0;i<p.rank;++i) {
        const auto& axis=p.axes[i];
        result+=","+n(axis.count)+","+n(axis.source_step)+","+n(axis.target_step);
      }
    }
    return result;
  }
  std::string key()const{return "rowcopy_"+parameter_matrix::compact_key(description());}
  std::string args()const{return " --row-copy "+description();}
  std::string copy_key()const{return "rowcopy_"+parameter_matrix::compact_key(copy_description());}
  std::string copy_args()const{return " --row-copy "+copy_description();}
};
// A stream describes only the smallest touched windows. Their origins are
// patched at submission time, allowing the same stream key at other offsets.
struct BoundPlan { Plan plan; uint64_t source_offset, target_offset; };
inline BoundPlan bind_window(const Plan& original) {
  if (original.copies.empty()) throw std::invalid_argument("row copy has no rectangles");
  int64_t source = original.copies.front().source, target = original.copies.front().target;
  uint64_t source_end = 0, target_end = 0;
  for (const auto& r : original.copies) {
    source = std::min(source, r.source); target = std::min(target, r.target);
    source_end = std::max(source_end, uint64_t(adam_layout::layout_sum(adam_layout::layout_sum(r.source,adam_layout::layout_product(r.count-1,r.source_step)),r.width)));
    target_end = std::max(target_end, uint64_t(adam_layout::layout_sum(adam_layout::layout_sum(r.target,adam_layout::layout_product(r.count-1,r.target_step)),r.width)));
  }
  Plan plan{size_t(source_end-uint64_t(source)),size_t(target_end-uint64_t(target)),{}};
  for (const auto& r : original.copies)
    plan.add(r.source-source,r.target-target,r.width,r.count,r.source_step,r.target_step);
  return {std::move(plan),uint64_t(source),uint64_t(target)};
}
inline bool same(const window_inputs::RowStorage& a,const window_inputs::RowStorage& b) {
  return a.strips==b.strips && a.wp==b.wp && a.rows==b.rows && a.row_stride==b.row_stride &&
      a.block_stride==b.block_stride && a.margin==b.margin && a.base==b.base && a.bytes==b.bytes;
}
inline int64_t pixel(const window_inputs::RowStorage& rows,const std::array<int64_t,4>& shape,
                     int64_t batch,int64_t channel,int64_t y,int64_t x) {
  using adam_layout::layout_sum;using adam_layout::layout_product;
  if(std::any_of(shape.begin(),shape.end(),[](int64_t value){return value<=0;}) || rows.base<0 || rows.block_stride<0 ||
      rows.strips!=1 || batch<0 || batch>=shape[0] || channel<0 || channel>=shape[1] ||
      y<0 || y>=shape[2] || x<0 || x>=shape[3] || rows.wp!=shape[3]+2 ||
      rows.rows!=layout_product(shape[0],layout_product(shape[2]+2,rows.wp)) ||
      (rows.row_stride!=64 && rows.row_stride!=128))throw std::invalid_argument("row copy source is not its declared raster");
  const int64_t block=channel/rows.row_stride,within=channel%rows.row_stride;
  if(block && (rows.row_stride!=128 || rows.block_stride<=0))throw std::invalid_argument("row copy has no source plane");
  const auto row=layout_sum(layout_product(batch,layout_sum(shape[2],2)),y);
  const auto pixel=layout_sum(layout_product(row,rows.wp),x);
  return layout_product(layout_sum(rows.base,layout_sum(layout_product(block,rows.block_stride),
      layout_sum(layout_product(pixel,rows.row_stride),within))),2);
}
inline window_inputs::RowStorage dw_output(const dw_stream::Plan& p,int64_t channels) {
  using adam_layout::layout_sum;using adam_layout::layout_product;
  if(channels<=0 || channels>dw_stream::kMaxDirectInputChunks*64 || p.groups<=0 || p.groups>dw_stream::kMaxGroups ||
      p.batch<=0 || p.strips<=0 || p.h<=0 || p.wp<=0)
    throw std::invalid_argument("dW rows require their bounded positive geometry");
  const int64_t stride=channels<=64?64:128;
  const int64_t span=layout_sum(layout_product(p.groups,dw_stream::kGroupOutRows),dw_stream::direct_tail(p.wp));
  const int64_t block=layout_product(layout_sum(span,p.wp+1),stride);
  const int64_t blocks=(channels+127)/128;
  return {p.strips,p.wp,layout_product(layout_product(p.batch,p.strips),layout_product(p.h+2,p.wp)),stride,block,p.wp+1,
      layout_product(p.wp+1,stride),size_t(layout_product(layout_product(block,blocks),2))};
}
inline Plan dw_sanitize(const dw_stream::Plan& p,bool input,const window_inputs::RowStorage& source) {
  if(p.stride2 || p.strips!=1 || p.grid_w!=p.w || p.wp!=p.w+2 || (input && p.cin!=p.real_cin))
    throw std::invalid_argument("single-strip rows require their unchanged dW geometry");
  const int64_t channels=input?p.cin:p.cout;
  if(channels<=0 || channels%64)throw std::invalid_argument("single-strip copy requires whole BF16 channel chunks");
  const std::array<int64_t,4> shape{p.batch,channels,p.h,p.w};
  const auto output=dw_output(p,channels);Plan result{source.bytes,output.bytes,{}};
  for(int64_t b=0;b<p.batch;++b)for(int64_t c=0;c<channels;c+=64)for(int64_t y=0;y<p.h;++y) {
    const int64_t target=2*(output.base+(c/output.row_stride)*output.block_stride+
        ((b*(p.h+2)+y)*p.wp)*output.row_stride+c%output.row_stride);
    result.add(pixel(source,shape,b,c,y,0),target,128,p.w,source.row_stride*2,output.row_stride*2);
  }
  return result;
}
inline Plan dw_gather(const dw_stream::Plan& p,bool input,const window_inputs::RowStorage& source) {
  using adam_layout::layout_product;
  if(!p.stride2 || p.strips<=1 || p.strip_out<=0 || p.real_cin<=0 || p.real_cin%64 || p.cout<=0 || p.cout%64 ||
      p.cin!=layout_product(p.real_cin,4) || p.grid_w!=p.strip_out+2 || p.wp!=p.grid_w+2)
    throw std::invalid_argument("row gather needs the actual stride-two strip geometry");
  const int64_t channels=input?p.cin:p.cout;
  const std::array<int64_t,4> shape{p.batch,input?p.real_cin:p.cout,input?2*p.h:p.h,input?2*p.w:p.w};
  const auto out=dw_output(p,channels);Plan result{source.bytes,out.bytes,{}};
  for(int64_t b=0;b<p.batch;++b)for(int64_t strip=0;strip<p.strips;++strip)
    for(int64_t c=0;c<channels;c+=64)for(int64_t y=0;y<p.h;++y) {
      const int64_t phase=input?c/p.real_cin:0,sc=input?c%p.real_cin:c;
      const int64_t sy=input?2*y+phase/2:y;
      // X's strip halo is a real neighbor; dY's halo must remain zero.
      const int64_t first=input?0:1,last=input?p.grid_w:p.grid_w-1;
      int64_t lo=first,hi=last;
      while(lo<hi && strip*p.strip_out+lo-1<0)++lo;
      while(hi>lo && strip*p.strip_out+hi-2>=p.w)--hi;
      if(lo==hi)continue;
      const int64_t sx=strip*p.strip_out+lo-1;
      const int64_t dst=2*(out.base+(c/out.row_stride)*out.block_stride+
          (((b*p.strips+strip)*(p.h+2)+y)*p.wp+lo)*out.row_stride+c%out.row_stride);
      result.add(pixel(source,shape,b,sc,sy,input?2*sx+phase%2:sx),dst,128,hi-lo,
          source.row_stride*(input?4:2),out.row_stride*2);
    }
  return result;
}
} // namespace row_copy
