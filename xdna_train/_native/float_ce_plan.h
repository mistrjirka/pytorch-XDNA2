#pragma once
#include "row_copy.h"
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace float_ce_plan {
constexpr size_t input_bytes=4096,output_bytes=4096,classes_per_frame=128;
// Streaming geometry is independent of the legacy private-frame transport.
// A two-read row may use only its explicitly reserved cache, never the rest
// of L1 (stack, RTPs, DMA slots and completion marker live there as well).
// Reserve one quarter of core L1 for the row cache. The fit threshold is
// floor(cache_bytes / element_bytes), i.e. 4096 Float or 8192 BF16 classes.
constexpr size_t row_cache_bytes=64*1024/4;
struct LogSoftmaxGeometry {
  size_t rows,classes,element_bytes;
  size_t row_bytes()const{return classes*element_bytes;}
  bool cached()const{return row_bytes()<=row_cache_bytes;}
  size_t reads()const{return cached()?2:3;}
  size_t rows_per_frame()const{return row_bytes()>input_bytes?1:input_bytes/row_bytes();}
  size_t frames()const{return 1+(rows-1)/rows_per_frame();}
  size_t tail_rows()const{return 1+(rows-1)%rows_per_frame();}
  // Oversized sweeps do not save logits or rounded exponentials. Pass 1
  // publishes the max; pass 2 consumes it and updates the pair with
  // log(sumexp); pass 3 consumes both in one regular scratch stream.
  size_t sweep_scratch_bytes()const {
    if(rows>SIZE_MAX/8)throw std::overflow_error("CE row scratch exceeds address width");
    return rows*8;
  }
};
inline LogSoftmaxGeometry log_softmax_geometry(size_t rows,size_t classes,bool bf16) {
  const size_t element=bf16?2:4;
  if(!rows || !classes || rows>UINT32_MAX || classes>UINT32_MAX || classes>SIZE_MAX/element/rows)
    throw std::invalid_argument("LogSoftmax dimensions exceed the stream ABI");
  return {rows,classes,element};
}
enum class Mode:uint32_t { LogSoftmax,LogSoftmaxBackward,NllForward,NllBackward };
enum class Reduction:uint32_t { None,Mean,Sum };
struct Operation {
  Mode mode;
  size_t rows,classes;
  Reduction reduction=Reduction::None;
  int64_t ignore=-100;
  bool weighted=false;
  std::optional<size_t> literal_gradient_producer;
  bool bf16=false;
};
// The current direct ABI double-buffers 4 KiB slots for each of two
// inputs and the result. Do not confuse that transport ceiling with the
// modeled standalone L1-cache threshold above.
struct DirectLogSoftmax {
  LogSoftmaxGeometry geometry;
  bool bf16,backward;
  // [channels, height, width, byte base, row pitch, pixel stride].
  std::optional<std::array<int64_t,6>> raster;
  std::string descriptor()const {
    auto text=std::to_string(geometry.rows)+"x"+std::to_string(geometry.classes)+"x"+std::to_string(bf16)+(backward?"x1":"");
    if(raster)for(auto value:*raster)text+="x"+std::to_string(value);
    return text;
  }
  bool use_raster(const std::array<int64_t,4>& s,const window_inputs::RowStorage& layout) {
    const auto [n,c,h,w]=s;
    if(!bf16 || backward || sweeps() || n!=int64_t(geometry.rows) || c<=0 || c%2 || c>layout.row_stride ||
        c>int64_t(geometry.classes) || h<=0 || w<=0 || h>1023 || w>1023 || c*h*w!=int64_t(geometry.classes))return false;
    const auto base=row_copy::pixel(layout,s,0,0,0,0);
    const auto last=row_copy::pixel(layout,s,n-1,0,h-1,w-1);
    const auto step=2*layout.row_stride, pitch=step*layout.wp;
    if((base|step|pitch)%4 || pitch*(h+2)>=4*(1<<20) || size_t(last+2*c)>layout.bytes)return false;
    raster=std::array<int64_t,6>{c,h,w,base,pitch,step};
    return true;
  }
  bool sweeps()const{return geometry.row_bytes()>input_bytes;}
  size_t scratch_bytes()const {
    const auto sideband=geometry.sweep_scratch_bytes();
    if(!backward)return sideband;
    if(geometry.classes>(SIZE_MAX-sideband)/4/geometry.rows)
      throw std::overflow_error("CE FP32 backward temporary exceeds address width");
    return sideband+geometry.rows*geometry.classes*4;
  }
  std::string key()const{return (sweeps()?"sweeps":"rows")+descriptor();}
  std::string args()const{return (sweeps()?"--log-softmax-sweeps ":"--log-softmax-rows ")+descriptor();}
};
inline std::optional<DirectLogSoftmax> direct_log_softmax(const Operation& op) {
  const bool back=op.mode==Mode::LogSoftmaxBackward;
  if(op.mode!=Mode::LogSoftmax && !back)return std::nullopt;
  const auto g=log_softmax_geometry(op.rows,op.classes,op.bf16);
  if(g.row_bytes()%4 || op.rows*g.row_bytes()>(size_t(1)<<28))return std::nullopt;
  return DirectLogSoftmax{g,op.bf16,back};
}
// Traffic forecast for weighted Float NLL only; not a claim of a usable
// stream. The in-core tile must reserve space beside the payload/carry slots.
struct NllWeightLookup {
  static constexpr uint64_t record_bytes=24, tile_weights=4096;
  uint64_t rows, classes;
  explicit NllWeightLookup(uint64_t r,uint64_t c):rows(r),classes(c) {
    if(!r || !c || r>UINT32_MAX || c>UINT32_MAX)
      throw std::invalid_argument("NLL weighted lookup exceeds record ABI");
  }
  uint64_t tiles()const{return 1+(classes-1)/tile_weights;}
  uint64_t weight_bytes()const{return classes*4;}
  uint64_t sideband_bytes()const{return rows*record_bytes;}
  uint64_t rescan_bytes()const{return sideband_bytes()*tiles();}
  bool bounded_join()const{return rescan_bytes()<=2*(sideband_bytes()+weight_bytes());}
  // Under the existing CE payload cap, a rejected tile join has at least
  // three tiles (C>=8193) and R>4096/3: use tiles<=C/4096+1 in the guard.
  // Hence R<=8191 and C<=49128. Both complete sequential inputs fit in
  // finite DMA chains if transported as slabs, even at worst-case skew.
  bool finite_index_inputs()const {
    constexpr uint64_t ring_bytes=2*256*4032; // two slots; 168 records/slot
    return sideband_bytes()<=ring_bytes && weight_bytes()<=ring_bytes;
  }
  // Forecast, not emitted commands. Initial runs are sorted in the core;
  // subsequent merge passes ping-pong compact records without reading logits.
  struct IndexedTraffic {uint64_t merge_passes_per_sort, sort_bytes, lookup_bytes, peak_scratch;};
  IndexedTraffic indexed_traffic(uint64_t initial_run_rows)const {
    if(!initial_run_rows)throw std::invalid_argument("NLL sort must form nonempty runs");
    uint64_t remaining=1+(rows-1)/initial_run_rows,levels=0;
    while(remaining>1){remaining=1+(remaining-1)/2;++levels;}
    const auto records=sideband_bytes();
    return {levels, 4*records*(levels+1), 2*records+weight_bytes(), 2*records};
  }
};
struct DirectNll {
  Operation op;
  bool indexed=false;
  size_t scratch_bytes()const{return indexed?2*op.rows*NllWeightLookup::record_bytes:0;}
  bool backward()const{return op.mode==Mode::NllBackward;}
  size_t label()const{return backward()?2:1;}
  size_t weight()const{return backward()?3:2;}
  std::string descriptor()const {
    const auto flags=unsigned(op.reduction)+(op.weighted?4:0)+(op.bf16?8:0)+(backward()?16:0);
    return std::to_string(op.rows)+"x"+std::to_string(op.classes)+"x"+std::to_string(flags)+"x"+std::to_string(op.ignore);
  }
  std::string key()const{return (indexed?"nll_indexed":"nll")+descriptor();}
  std::string args()const{return (indexed?"--nll-indexed ":"--nll-rows ")+descriptor();}
};
inline std::optional<DirectNll> direct_nll(const Operation& op) {
  if(op.mode!=Mode::NllForward && op.mode!=Mode::NllBackward)return std::nullopt;
  if(!op.rows || !op.classes || op.rows>(size_t(1)<<25) ||
     (op.bf16 && (op.classes%2 || op.weighted || op.reduction==Reduction::None)))return std::nullopt;
  const size_t item=op.bf16?2:4;
  if(op.classes>(size_t(1)<<28)/item || op.rows>(size_t(1)<<28)/(op.classes*item))return std::nullopt;
  if(op.classes<=input_bytes/item)return DirectNll{op};
  if(!op.bf16 && op.weighted && op.rows<=8191 && op.classes>=8193 && op.classes<=49128) {
    const NllWeightLookup lookup(op.rows,op.classes);
    if(!lookup.bounded_join() && lookup.finite_index_inputs())return DirectNll{op,true};
  }
  return std::nullopt;
}
struct Transfer {size_t argument;row_copy::Plan plan;};
struct Output {size_t index;row_copy::Plan plan;};
struct Chunk {
  std::array<uint32_t,input_bytes/4> controls{};
  std::vector<Transfer> reads;
  std::vector<Output> writes;
  bool carry=false;
  std::string key()const{return "n1";}
  std::string args()const{return "--tasks 1";}
};
inline std::vector<Chunk> chunks(const Operation& op) {
  if(!op.rows || op.rows>4096 || !op.classes || op.classes>classes_per_frame)
    throw std::invalid_argument("Float CE exceeds bounded row frames");
  if(op.bf16 && (op.classes%2 || op.weighted || op.reduction==Reduction::None &&
      (op.mode==Mode::NllForward || op.mode==Mode::NllBackward)))
    throw std::invalid_argument("BF16 CE requires aligned rows and unweighted reduced NLL");
  const size_t element=op.bf16?2:4;
  const size_t row_bytes=op.classes*element,tensor_bytes=op.rows*row_bytes,label_bytes=op.rows*8;
  const bool log=op.mode==Mode::LogSoftmax || op.mode==Mode::LogSoftmaxBackward;
  const bool backward=op.mode==Mode::LogSoftmaxBackward || op.mode==Mode::NllBackward;
  const size_t input_index=backward?1:0;
  std::vector<Chunk> result;
  for(size_t row=0;row<op.rows;++row) {
    Chunk c;
    c.controls[0]=uint32_t(op.mode);c.controls[1]=uint32_t(op.classes);c.controls[2]=uint32_t(op.reduction);
    c.controls[7]=uint32_t((row==0?1:0)|(row+1==op.rows?2:0)|(op.weighted?4:0)|(op.bf16?8:0));
    if(op.bf16 && op.mode==Mode::NllForward){c.controls[14]=uint32_t(row);c.controls[15]=uint32_t(op.rows);}
    const uint64_t ignore=uint64_t(op.ignore);
    c.controls[10]=uint32_t(ignore);c.controls[11]=uint32_t(ignore>>32);
    auto add_read=[&](size_t arg,size_t bytes,int64_t source,int64_t target,int64_t length) {
      row_copy::Plan p{bytes,input_bytes,{}};p.add(source,target,length,1,length,length);
      c.reads.push_back({arg,std::move(p)});
    };
    auto add_write=[&](size_t index,size_t bytes,int64_t source,int64_t target,int64_t length) {
      row_copy::Plan p{output_bytes,bytes,{}};p.add(source,target,length,1,length,length);
      c.writes.push_back({index,std::move(p)});
    };
    if(op.mode==Mode::LogSoftmax) add_read(0,tensor_bytes,row*row_bytes,64*4,row_bytes);
    if(op.mode==Mode::LogSoftmaxBackward) {
      add_read(0,tensor_bytes,row*row_bytes,64*4,row_bytes);
      add_read(1,tensor_bytes,row*row_bytes,192*4,row_bytes);
    }
    if(!log) {
      const size_t label_index=backward?2:1,weight_index=backward?3:2;
      add_read(input_index,tensor_bytes,row*row_bytes,64*4,row_bytes);
      add_read(label_index,label_bytes,row*8,8*4,8);
      if(op.weighted)add_read(weight_index,row_bytes,0,320*4,row_bytes);
      if(backward) {
        const size_t grad_bytes=op.reduction==Reduction::None?op.rows*element:4;
        add_read(0,grad_bytes,op.reduction==Reduction::None?row*4:0,4*4,4);
        add_read(6,4,0,13*4,4);
      }
    }
    if(log || backward)add_write(0,tensor_bytes,0,row*row_bytes,row_bytes);
    else {
      c.carry=row!=0;
      if(op.reduction==Reduction::None)add_write(0,op.rows*4,0,row*4,4);
      else if(row+1==op.rows)add_write(0,4,128*4,0,4);
      if(row+1==op.rows)add_write(1,4,129*4,0,4);
    }
    result.push_back(std::move(c));
  }
  return result;
}
} // namespace float_ce_plan
