#pragma once
#include "row_copy.h"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace loss_reduce_stream {
// Runtime argument 3 for the unordered counted reductions (32 FP32 words).
constexpr size_t partials_bytes = 8 * 4 * sizeof(uint32_t);
enum class Kind { FloatSum=1, FloatMean=2, Norm=3, Singleton=4, Bf16Mean=5,
                  FloatMap=6, BackwardMean=7, BackwardSum=8, Derivative=10, Multiply=11,
                  Abs=12, Sign=13, Subtract=15, Bf16Relu=16 };
struct Plan {
  int64_t count;
  Kind kind;
  int field;
  Plan(int64_t n,Kind mode,int source_field=0): count(n),kind(mode),field(source_field) {
    if (count<=0 || count>INT32_MAX || int(kind)<1 || int(kind)>16 || int(kind)==9 || int(kind)==14 || field<0 || field>3 ||
        (field && kind!=Kind::Norm && kind!=Kind::Singleton) || (kind==Kind::Singleton && count!=1))
      throw std::invalid_argument("invalid counted loss reduction");
  }
  bool has_partials() const { return kind==Kind::FloatSum || kind==Kind::FloatMean || kind==Kind::Bf16Mean; }
  std::string key()const {
    return "reduce_n"+std::to_string(count)+"_m"+std::to_string(int(kind))+"_f"+std::to_string(field);
  }
  std::string args()const {
    return "--loss-reduce "+std::to_string(count)+","+std::to_string(int(kind))+","+std::to_string(field);
  }
};
struct Rows {
  std::array<int64_t,4> shape;
  int64_t base,stride,wp,block_stride,output_base=0,output_stride=0,output_block_stride=0;
  bool reverse,planar;
  bool word_planar()const{return planar && ((shape[2]%2 && shape[3]%2) || shape[1]>stride);}
  bool blocked()const{return !planar && shape[1]>stride;}
  Rows(std::array<int64_t,4> dims,const window_inputs::RowStorage& layout,const window_inputs::RowStorage* output=nullptr,
       bool reverse_operands=false,bool planar_output=false)
      :shape(dims),base(row_copy::pixel(layout,dims,0,0,0,0)),stride(layout.row_stride),wp(layout.wp),block_stride(layout.block_stride),
       reverse(reverse_operands),planar(planar_output) {
    using adam_layout::layout_product;
    const auto [b,c,h,w]=shape;
    if((planar && output) || (blocked() && (stride!=128 || (!output && c>4096) || block_stride<layout_product(layout.rows,128) || block_stride%2)) || layout_product(layout_product(b,c),layout_product(h,w))>(1<<24) || base%4)
      throw std::invalid_argument("unsupported BF16 MSE row geometry");
    const auto last_channel=word_planar()?((c-1)&~int64_t(1)):blocked()?((c-1)/128*128):0;
    const auto last=row_copy::pixel(layout,shape,b-1,last_channel,h-1,w-1);
    const auto width=word_planar()?4:blocked()?256*(1+(h%2 && w%2)):((c+1)&~int64_t(1))*2;
    if(uint64_t(adam_layout::layout_sum(last,width))>layout.bytes)
      throw std::invalid_argument("BF16 MSE row envelope exceeds its publication");
    if(output) {
      output_base=row_copy::pixel(*output,shape,0,0,0,0);output_stride=output->row_stride;
      output_block_stride=output->block_stride;
      const auto end=row_copy::pixel(*output,shape,b-1,last_channel,h-1,w-1);
      if((blocked()?(output_stride!=128 || output_block_stride<layout_product(output->rows,128) || output_block_stride%2):c>output_stride) ||
          output_base%4 || uint64_t(adam_layout::layout_sum(end,width))>output->bytes)
        throw std::invalid_argument("BF16 MSE output envelope exceeds its private rows");
    }
  }
  std::string key()const {
    const auto n=[](int64_t x){return std::to_string(x);};
    if(blocked())return "reduce_blocked_"+n(shape[0])+"_"+n(shape[1])+"_"+n(shape[2])+"_"+n(shape[3])+"_"+n(block_stride)+"_"+n(output_block_stride)+"_"+n(reverse);
    if(word_planar())return "reduce_odd_planar_"+n(shape[0])+"_"+n(shape[1])+"_"+n(shape[2])+"_"+n(shape[3])+"_"+n(stride)+"_"+n(wp)+"_"+n(block_stride)+"_"+n(reverse);
    return "reduce_rows_b"+n(shape[0])+"_c"+n(shape[1])+"_h"+n(shape[2])+"_w"+n(shape[3])+"_s"+n(stride)+(output_stride?"_d"+n(output_stride):"")+(planar?"_planar":"")+(reverse?"_rev":"");
  }
  std::string args()const {
    const auto n=[](int64_t x){return std::to_string(x);};
    if(blocked())return "--loss-reduce blocked,"+n(shape[0])+","+n(shape[1])+","+n(shape[2])+","+n(shape[3])+","+n(block_stride)+","+n(output_block_stride)+","+n(reverse);
    if(word_planar())return "--loss-reduce odd,"+n(shape[0])+","+n(shape[1])+","+n(shape[2])+","+n(shape[3])+","+n(stride)+","+n(wp)+","+n(block_stride)+","+n(reverse);
    return "--loss-reduce "+n(shape[0])+","+n(shape[1])+","+n(shape[2])+","+n(shape[3])+","+n(stride)+","+n(wp)+(planar?std::string(",0,")+(reverse?"1":"0")+",1":reverse?","+n(output_stride)+",1":output_stride?","+n(output_stride):"");
  }
};
} // namespace loss_reduce_stream
