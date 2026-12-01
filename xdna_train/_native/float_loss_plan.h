#pragma once
#include "row_copy.h"
#include "dense_linear.h"
#include "step_graph.h"
#include <array>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <vector>

// Device-frame lowering geometry. A chunk is a single dependent dispatch;
// reduction carry is a separate four-byte device copy from the preceding
// chunk's result into the next chunk's header, not a host read.
namespace float_loss_plan {
constexpr size_t input_bytes=4096, output_bytes=4096, values=128;
constexpr int64_t x_offset=64*4, y_offset=192*4, grad_offset=320*4, carry_offset=5*4;
enum class Mode:uint32_t { Widen, Narrow, Forward, Backward,
  Sub=8, Abs, Sign, Mul, DivCount, Mean, Fill, Sigmoid, LogSigmoid, Bf16Relu };
enum class Reduction:uint32_t { None, Mean, Sum };
struct Operation {
  Mode mode;
  Reduction reduction=Reduction::None;
  size_t count=0;
  std::array<int64_t,4> shape{};
  std::optional<size_t> literal_gradient_producer;
  bool flat=false;
  std::vector<size_t> arguments;
  std::vector<bool> scalar_inputs;
  size_t output_argument=0;
  uint32_t literal=0;
};
inline std::optional<Operation> dense_relu(const step_graph::Tensor& target,const dense_linear::Logical& dense) {
  if(dense.direction!=dense_linear::Direction::Forward || !target.xdna || target.offset ||
     target.dtype!="BFloat16" || !step_graph::contiguous(target) || target.sizes!=dense.output_shape())return std::nullopt;
  size_t count=1;
  for(auto d:target.sizes) {
    if(d<=0 || size_t(d)>size_t(INT32_MAX)/count)return std::nullopt;
    count*=size_t(d);
  }
  // An in-place DMA must not write the allocation's padding halfword.
  if(count%2)return std::nullopt;
  Operation op{Mode::Bf16Relu};op.count=count;op.flat=true;op.arguments={0};op.scalar_inputs={false};
  return op;
}
// For a whole contiguous Float mean, feed payload directly from its BO.
// The tail is always positive (an exact multiple uses a full tail frame).
struct MeanStream {
  size_t count;
  explicit MeanStream(size_t n):count(n) {
    if(!n || n>UINT32_MAX)throw std::invalid_argument("Float mean count exceeds the stream ABI");
  }
  size_t full_frames()const{return (count-1)/(input_bytes/4);}
  size_t tail()const{return 1+(count-1)%(input_bytes/4);}
  std::string key()const{return "mean"+std::to_string(count);}
  std::string args()const{return "--reduce-mean "+std::to_string(count);}
};
// Single action, common physical BF16 layout. Bind input BOs at ports 0/1
// and a fresh output BO at port 2. Every offset is word-aligned; an odd
// tail needs a complete word in each BO (the extra output halfword is zero).
struct Bf16AddStream {
  size_t count;
  explicit Bf16AddStream(size_t n):count(n) {
    if(!n || n>UINT32_MAX)throw std::invalid_argument("BF16 add count exceeds the stream ABI");
  }
  size_t bytes()const{return ((count+1)/2)*4;}
  std::string key()const{return "bf16add"+std::to_string(count);}
  std::string args()const{return "--bf16-add "+std::to_string(count);}
};
// Source is the padded common BF16 G layout. Bind port 2 to the first
// FP32 G prefix in S (the remaining fields of each Adam chunk are skipped).
struct Bf16AdamWidenStream {
  size_t count;
  explicit Bf16AdamWidenStream(size_t n):count(n) {
    if(!n || n>UINT32_MAX || n%adam_layout::kChunk)
      throw std::invalid_argument("BF16 Adam widen needs complete physical Adam chunks");
  }
  size_t bytes()const{return count*2;}
  size_t chunks()const{return count/adam_layout::kChunk;}
  size_t destination_bytes()const{return (chunks()-1)*adam_layout::kInObj*2+adam_layout::kChunk*4;}
  std::string key()const{return "bf16adamwiden"+std::to_string(count);}
  std::string args()const{return "--bf16-adam-widen "+std::to_string(count);}
};
// Affine physical planes over the original BF16 dY. Logical height/width
// exclude the raster halo. The dense case skips the padded batch tail.
struct Bf16ColumnSumStream {
  int64_t batch,channels,height,width,pitch,plane_rows,lanes,plane_stride,group_stride;
  size_t source_offset=0;
  Bf16ColumnSumStream(int64_t n,int64_t c,int64_t h,int64_t w,const window_inputs::RowStorage& r)
      :batch(n),channels(c),height(h),width(w),pitch(r.wp),plane_rows(r.rows),lanes(r.row_stride),
       plane_stride(r.block_stride),group_stride(0) {
    using adam_layout::layout_product;
    using adam_layout::layout_sum;
    if(n<=0 || c<=0 || h<=0 || w<=0 || r.strips!=1 || r.base<0 || r.block_stride<0 ||
       r.wp!=layout_sum(w,2) || r.rows!=layout_product(n,layout_product(layout_sum(h,2),r.wp)) ||
       (lanes!=64 && lanes!=128 && !(lanes==4 && c<=lanes)) || (c>lanes && !plane_stride))
      throw std::invalid_argument("invalid BF16 bias raster");
    source_offset=size_t(layout_product(r.base,2));
    check();
    if(source_offset>r.bytes || source_bytes()>r.bytes-source_offset)
      throw std::invalid_argument("BF16 bias raster exceeds original dY allocation");
  }
  explicit Bf16ColumnSumStream(const dense_linear::SampleRows& s)
      :batch(s.batch),channels(s.channels),height(1),width(s.panel_groups()*dense_linear::kGroup),pitch(width),
       plane_rows(width),lanes(dense_linear::kReduction),plane_stride(plane_rows*lanes),
       group_stride(adam_layout::layout_product(s.chunks(),plane_stride)) { check(); }
  static Bf16ColumnSumStream compact_nchw(int64_t n,int64_t c,int64_t h,int64_t w) {
    using adam_layout::layout_product;
    if(n<=0 || c<=0 || h<=0 || w<=0 || n>INT32_MAX || c>INT32_MAX ||
       layout_product(h,w)>INT32_MAX/2)
      throw std::invalid_argument("invalid compact BF16 bias extent");
    Bf16ColumnSumStream recipe;
    recipe.batch=n;recipe.channels=c;recipe.height=h;recipe.width=w;
    (void)recipe.source_bytes();
    (void)recipe.partials_bytes();
    return recipe;
  }
  bool compact()const{return lanes==0;}
  int64_t planes()const{return 1+(channels-1)/(compact()?2:lanes);}
  int64_t groups()const{return group_stride?1+(batch-1)/plane_rows:1;}
  int64_t input_rows()const{return group_stride?batch:plane_rows;}
  size_t destination_bytes()const{return size_t((channels+1)/2)*4;}
  size_t partials_bytes() const {
    using adam_layout::layout_product;
    using adam_layout::layout_sum;
    if (!compact()) return group_stride ? 0 : size_t(layout_product(channels,4));
    const auto spatial = layout_product(height,width);
    const auto odd = (channels & spatial) & 1;
    auto frames = [&](int64_t active) {
      const auto width = layout_product(active,spatial);
      const auto envelope = layout_sum(width,width%2 ? 1 : 2*odd);
      return envelope / std::gcd(int64_t(input_bytes/2),envelope);
    };
    const auto per_batch = layout_sum(layout_product(channels/2,frames(2)), (channels%2)*frames(1));
    return size_t(layout_product(layout_product(batch,per_batch),8));
  }
  size_t source_bytes()const {
    using adam_layout::layout_product;using adam_layout::layout_sum;
    if(compact()) {
      const auto values=layout_product(layout_product(batch,channels),layout_product(height,width));
      return size_t(layout_product(values/2+values%2,4));
    }
    const auto rows=group_stride?1+(batch-1)%plane_rows:plane_rows;
    return size_t(layout_product(2,layout_sum(layout_product(groups()-1,group_stride),
        layout_sum(layout_product(planes()-1,plane_stride),layout_product(rows,lanes)))));
  }
  void check()const {
    if(batch<=0 || channels<=0 || input_rows()<=0 || uint64_t(input_rows())>UINT32_MAX ||
       uint64_t(channels)>UINT32_MAX || uint64_t(pitch)>UINT32_MAX || uint64_t(height)>UINT32_MAX ||
       source_offset%4 || plane_stride%2 || group_stride%2)
      throw std::invalid_argument("BF16 bias geometry exceeds the stream ABI");
    (void)source_bytes();
    (void)partials_bytes();
  }
  std::string descriptor()const {
    return std::to_string(batch)+"x"+std::to_string(channels)+"x"+std::to_string(height)+"x"+
        std::to_string(width)+"x"+std::to_string(pitch)+"x"+std::to_string(plane_rows)+"x"+
        std::to_string(lanes)+"x"+std::to_string(plane_stride)+"x"+std::to_string(group_stride);
  }
  std::string key()const{return "bias"+descriptor();}
  std::string args()const{return "--bf16-column-sum "+descriptor();}
 private:
  Bf16ColumnSumStream():batch(0),channels(0),height(0),width(0),pitch(0),plane_rows(0),lanes(0),plane_stride(0),group_stride(0){}
};
struct Chunk {
  std::array<uint32_t,input_bytes/4> controls{};
  std::vector<row_copy::Plan> reads;
  row_copy::Plan write;
  std::optional<row_copy::Plan> write_aux;
  bool carry=false;
  explicit Chunk(size_t result_bytes):write{output_bytes,result_bytes,{}} {}
  std::string key() const { return "n1"; }
  std::string args() const { return "--tasks 1"; }
};
struct Batch {
  size_t first,count;
  std::vector<row_copy::BoundPlan> reads;
  std::optional<row_copy::BoundPlan> write,write_aux;
};
inline Batch batch_range(const std::vector<Chunk>& chunks,size_t first,size_t count) {
  Batch batch{first,count,{},{},{}};
  const auto combine=[&](size_t argument,bool output,bool auxiliary) -> std::optional<row_copy::BoundPlan> {
    std::optional<row_copy::Plan> joined;
    for(size_t k=0;k<count;++k) {
      const auto& chunk=chunks[first+k];
      const row_copy::Plan* part=output?(auxiliary?(chunk.write_aux?&*chunk.write_aux:nullptr):&chunk.write):
          (argument<chunk.reads.size()?&chunk.reads[argument]:nullptr);
      if(!part || part->copies.empty())continue;
      if(!joined)joined=output?row_copy::Plan{count*output_bytes,part->target_bytes,{}}:
          row_copy::Plan{part->source_bytes,count*input_bytes,{}};
      if((output && joined->target_bytes!=part->target_bytes) || (!output && joined->source_bytes!=part->source_bytes))
        throw std::invalid_argument("Float batch source or destination extent changed");
      for(const auto& r:part->copies)
        joined->add(r.source+(output?int64_t(k*output_bytes):0),r.target+(output?0:int64_t(k*input_bytes)),
            r.width,r.count,r.source_step,r.target_step);
    }
    if(!joined)return std::nullopt;
    // These Float frame legs connect distinct allocations. Each frame owns
    // its ingress slot, and each egress owns disjoint logical output words.
    // Group the full and fringe geometry before coalescing affine axes, so
    // an alternating fringe cannot force a separate shim program per frame.
    const auto geometry=[](const row_copy::Rectangle& r) {
      return std::tuple{r.width,r.count,r.source_step,r.target_step};
    };
    std::stable_sort(joined->copies.begin(),joined->copies.end(),[&](const auto& a,const auto& b) {
      return geometry(a)<geometry(b);
    });
    return row_copy::bind_window(*joined);
  };
  for(size_t argument=0;argument<chunks[first].reads.size();++argument) {
    auto read=combine(argument,false,false);
    if(!read)throw std::invalid_argument("Float batch lost an input");
    batch.reads.push_back(std::move(*read));
  }
  batch.write=combine(0,true,false);batch.write_aux=combine(0,true,true);
  return batch;
}
// One batch per op: the kernel loops all frames through an RTP task count
// and the DMA replays one template per 256-frame wave (no per-batch fan-out).
inline std::vector<Batch> batch_all(const std::vector<Chunk>& chunks) {
  if(chunks.empty())return {};
  return {batch_range(chunks,0,chunks.size())};
}
inline void check_bytes(size_t bytes) {
  if(!bytes || bytes>(size_t(1)<<28) || bytes%4)throw std::invalid_argument("Float frame allocation outside DMA bounds");
}
inline std::vector<Chunk> mse(size_t count,Reduction reduction,bool backward) {
  if(!count || count>UINT32_MAX || count>values*4096)
    throw std::invalid_argument("Float MSE element count outside frame bounds");
  const size_t bytes=count*4;
  std::vector<Chunk> chunks;
  // ceil(values-count / 128): one 128-value frame per chunk (4 KiB input).
  for(size_t first=0;first<count;first+=values) {
    const size_t n=std::min(values,count-first);
    Chunk chunk(backward || reduction==Reduction::None?bytes:4);
    chunk.controls[0]=uint32_t(backward?Mode::Backward:Mode::Forward);
    chunk.controls[1]=uint32_t(n);chunk.controls[2]=uint32_t(reduction);chunk.controls[3]=uint32_t(count);
    chunk.controls[6]=uint32_t(first==0);chunk.controls[7]=uint32_t(first+n==count);
    row_copy::Plan x{bytes,input_bytes,{}},y{bytes,input_bytes,{}};
    x.add(first*4,x_offset,n*4,1,n*4,n*4);
    y.add(first*4,y_offset,n*4,1,n*4,n*4);
    chunk.reads.push_back(std::move(x));chunk.reads.push_back(std::move(y));
    if(backward) {
      row_copy::Plan grad{reduction==Reduction::None?bytes:4,input_bytes,{}};
      const size_t len=reduction==Reduction::None?n*4:4;
      grad.add(reduction==Reduction::None?first*4:0,reduction==Reduction::None?grad_offset:16,len,1,len,len);
      chunk.reads.push_back(std::move(grad));
    }
    chunk.carry=!backward && reduction!=Reduction::None && first!=0;
    if(backward || reduction==Reduction::None)
      chunk.write.add(0,first*4,n*4,1,n*4,n*4);
    else if(first+n==count)chunk.write.add(0,0,4,1,4,4);
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}
inline std::vector<Chunk> elementwise(const Operation& op) {
  if(!op.count || op.count>values*4096)throw std::invalid_argument("Float elementwise count outside frame bounds");
  const size_t bytes=op.count*4;
  std::vector<Chunk> chunks;
  // ceil(element count / 128): one 128-value frame per chunk (4 KiB input).
  for(size_t first=0;first<op.count;first+=values) {
    const size_t n=std::min(values,op.count-first);
    Chunk chunk(op.mode==Mode::Mean?4:bytes);
    chunk.controls[0]=uint32_t(op.mode);chunk.controls[1]=uint32_t(n);
    chunk.controls[3]=uint32_t(op.count);chunk.controls[4]=op.literal;
    chunk.controls[6]=uint32_t(first==0);chunk.controls[7]=uint32_t(first+n==op.count);
    for(size_t i=0;i<op.arguments.size();++i) {
      const bool scalar=op.scalar_inputs.at(i);
      chunk.controls[8+i]=uint32_t(scalar);
      row_copy::Plan read{scalar?4:bytes,input_bytes,{}};
      const size_t width=scalar?4:n*4;
      read.add(scalar?0:first*4,i?y_offset:x_offset,width,1,width,width);
      chunk.reads.push_back(std::move(read));
    }
    chunk.carry=op.mode==Mode::Mean && first!=0;
    if(op.mode!=Mode::Mean)chunk.write.add(0,first*4,n*4,1,n*4,n*4);
    else if(first+n==op.count)chunk.write.add(0,0,4,1,4,4);
    if(op.mode==Mode::LogSigmoid) {
      chunk.write_aux=row_copy::Plan{output_bytes,bytes,{}};
      chunk.write_aux->add(values*4,first*4,n*4,1,n*4,n*4);
    }
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}
// A scalar owns the spare lane in its allocation's first word. The core
// writes zero into that lane; only the first halfword is logically visible.
inline std::vector<Chunk> narrow_flat(size_t count) {
  if(!count || (count>1 && count%2) || count>values*4096)
    throw std::invalid_argument("contiguous BF16 cast requires a scalar or bounded even element count");
  const size_t source_bytes=count*4,target_bytes=std::max<size_t>(4,count*2);
  std::vector<Chunk> chunks;
  // ceil(values-count / 128): one 128-value frame per chunk (4 KiB input).
  for(size_t first=0;first<count;first+=values) {
    const size_t n=std::min(values,count-first);
    Chunk chunk(target_bytes);
    chunk.controls[0]=uint32_t(Mode::Narrow);chunk.controls[1]=uint32_t(n);
    row_copy::Plan read{source_bytes,input_bytes,{}};
    read.add(first*4,x_offset,n*4,1,n*4,n*4);
    chunk.reads.push_back(std::move(read));
    const size_t drain=std::max<size_t>(4,n*2);
    chunk.write.add(0,first*2,drain,1,drain,drain);
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}
inline std::vector<Chunk> widen_flat(size_t count) {
  if (!count || count%2 || count>values*4096)
    throw std::invalid_argument("contiguous BF16 cast requires bounded even element count");
  std::vector<Chunk> chunks;
  // ceil(values-count / 128): one 128-value frame per chunk (4 KiB input).
  for(size_t first=0;first<count;first+=values) {
    const size_t n=std::min(values,count-first);
    Chunk chunk(count*4);
    chunk.controls[0]=uint32_t(Mode::Widen);chunk.controls[1]=uint32_t(n);
    row_copy::Plan read{count*2,input_bytes,{}};
    read.add(first*2,x_offset,n*2,1,n*2,n*2);
    chunk.reads.push_back(std::move(read));chunk.write.add(0,first*4,n*4,1,n*4,n*4);
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}
// Map padded BF16 row tiles to logical NCHW Float slices, and back. Each
// frame contains whole aligned channel pairs; padded tail lanes are never
// written to the logical Float output.
inline std::vector<Chunk> cast(const std::array<int64_t,4>& shape,
                               const window_inputs::RowStorage& rows,bool to_float) {
  using adam_layout::layout_product;
  for(auto n:shape)if(n<=0)throw std::invalid_argument("Float cast requires positive NCHW shape");
  const auto spatial=layout_product(shape[2],shape[3]);
  const auto count=layout_product(layout_product(shape[0],shape[1]),spatial);
  const size_t bytes=size_t(layout_product(count,4));check_bytes(bytes);check_bytes(rows.bytes);
  std::vector<Chunk> chunks;
  if(shape[1]%64==0) {
    if(count/64>4096)throw std::invalid_argument("Float cast exceeds bounded task count");
    // One task per 64-channel pixel column: batch * (channels/64) * height * width tasks.
    for(int64_t b=0;b<shape[0];++b)for(int64_t c=0;c<shape[1];c+=64)
      for(int64_t y=0;y<shape[2];++y)for(int64_t x=0;x<shape[3];++x) {
        const auto pixel=row_copy::pixel(rows,shape,b,c,y,x);
        const auto logical=layout_product(layout_product(b,shape[1])+c,spatial)+y*shape[3]+x;
        Chunk chunk(to_float?bytes:rows.bytes);
        chunk.controls[0]=uint32_t(to_float?Mode::Widen:Mode::Narrow);chunk.controls[1]=64;
        row_copy::Plan read{to_float?rows.bytes:bytes,input_bytes,{}};
        if(to_float) {
          read.add(pixel,x_offset,128,1,128,128);
          chunk.write.add(0,logical*4,4,64,4,spatial*4);
        } else {
          read.add(logical*4,x_offset,4,64,spatial*4,4);
          chunk.write.add(0,pixel,128,1,128,128);
        }
        chunk.reads.push_back(std::move(read));chunks.push_back(std::move(chunk));
      }
    return chunks;
  }
  // One task per channel-group row segment: batch * ceil(channels/64) * height * ceil(width/pixels) tasks.
  for(int64_t b=0;b<shape[0];++b)for(int64_t c0=0;c0<shape[1];c0+=64) {
    const int64_t channels=std::min<int64_t>(64,shape[1]-c0);
    const int64_t lanes=(channels+1)&~int64_t(1),pixels=values/lanes;
    for(int64_t y=0;y<shape[2];++y)for(int64_t x=0;x<shape[3];x+=pixels) {
      const int64_t n=std::min(pixels,shape[3]-x);
      const auto pixel=row_copy::pixel(rows,shape,b,c0,y,x);
      Chunk chunk(to_float?bytes:rows.bytes);
      chunk.controls[0]=uint32_t(to_float?Mode::Widen:Mode::Narrow);
      chunk.controls[1]=uint32_t(n*lanes);
      row_copy::Plan read{to_float?rows.bytes:bytes,input_bytes,{}};
      if(to_float)read.add(pixel,x_offset,lanes*2,n,rows.row_stride*2,lanes*2);
      // Choose the shorter equivalent rectangle list. Both variants preserve
      // NCHW logical order and omit every padded lane.
      if(channels<=n) {
        for(int64_t c=0;c<channels;++c) {
          const auto logical=((b*shape[1]+c0+c)*spatial+y*shape[3]+x)*4;
          if(to_float)chunk.write.add(c*4,logical,4,n,lanes*4,4);
          else read.add(logical,x_offset+c*4,4,n,4,lanes*4);
        }
      } else {
        for(int64_t p=0;p<n;++p) {
          const auto logical=((b*shape[1]+c0)*spatial+y*shape[3]+x+p)*4;
          if(to_float)chunk.write.add(p*lanes*4,logical,4,channels,4,spatial*4);
          else read.add(logical,x_offset+p*lanes*4,4,channels,spatial*4,4);
        }
      }
      if(!to_float)chunk.write.add(0,pixel,lanes*2,n,lanes*2,rows.row_stride*2);
      chunk.reads.push_back(std::move(read));chunks.push_back(std::move(chunk));
    }
  }
  if(chunks.size()>4096)throw std::invalid_argument("Float cast exceeds bounded task count");
  return chunks;
}
} // namespace float_loss_plan
