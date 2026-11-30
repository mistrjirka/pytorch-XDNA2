#pragma once

#include "exact_float_bits.h"
#include "fp32_bf16_bits.h"
#include <cstdint>

namespace max_pool_stripe {
template<class Coord> struct AxisGeometry {
  Coord input, output, kernel, stride, padding, dilation;
};
using Axis = AxisGeometry<int64_t>;
// Native/Python admission bounds device coordinates before dispatch. Keep
// variable divisions at i32: pinned Peano cannot link i64 divide/remainder.
using CoreAxis = AxisGeometry<int32_t>;

inline int64_t output_size(Axis a,bool ceil_mode) {
  const auto effective=(a.kernel-1)*a.dilation+1;
  const auto numerator=a.input+2*a.padding-effective+(ceil_mode?a.stride-1:0);
  // Signed floor division (the numerator may be negative).
  auto out=numerator/a.stride-(numerator%a.stride<0)+1;
  if(ceil_mode && out>0 && (out-1)*a.stride>=a.input+a.padding) --out;
  return out;
}

template<class Coord>
inline Coord ceil_div_positive(Coord n,Coord d) { return n/d+(n%d!=0); }

// Static stripe placement: split L1 evenly between retained rows and
// transport/dispatch. A word-aligned BF16 row plus its i64 indices needs
// five shares; ingress and egress each reserve one such group. Use the
// largest power-of-two share fitting that half, leaving the remainder for
// dispatch, measured stack and alignment. Keep the Python layout in sync.
constexpr int64_t core_data_bytes=64*1024, carry_bytes=core_data_bytes/2;
constexpr int64_t row_bytes=[] {
  int64_t n=1;
  while (2*n*2*5<=core_data_bytes-carry_bytes) n*=2;
  return n;
}();
constexpr int64_t index_bytes=4*row_bytes, result_bytes=row_bytes+index_bytes;
template<class Coord>
inline Coord retained_rows(AxisGeometry<Coord> y,bool backward) {
  const Coord span=(y.kernel-1)*y.dilation;
  const Coord retained=backward?span/y.stride+1:span+1;
  const Coord rows=backward?y.output:y.input;
  return retained<rows?retained:rows;
}
template<class Coord>
inline Coord first_input(AxisGeometry<Coord> a,Coord output) {
  auto first=output*a.stride-a.padding;
  if(first<0)first+=ceil_div_positive(-first,a.dilation)*a.dilation;
  return first;
}
template<class Coord>
inline Coord input_end(AxisGeometry<Coord> a,Coord output) {
  const auto end=output*a.stride-a.padding+(a.kernel-1)*a.dilation+1;
  return end<a.input?end:a.input;
}
inline bool empty_window(Axis y,Axis x,int64_t oy,int64_t ox) {
  return first_input(y,oy)>=input_end(y,oy) || first_input(x,ox)>=input_end(x,ox);
}
template<class Coord>
inline int64_t nominal_index(AxisGeometry<Coord> y,AxisGeometry<Coord> x,Coord oy,Coord ox) {
  return int64_t(first_input(y,oy))*x.input+first_input(x,ox);
}
inline bool valid_backward_index(int64_t index,int64_t input_plane) {
  return index==-1 || (index>=0 && index<input_plane);
}
constexpr const char* invalid_backward_index =
    "max_pool backward index outside input plane, PyTorch behaviour undefined";

// Classify the stamped forward's index coverage from geometry only. An
// empty X window chooses the maximum nominal Y and vice versa when checking
// the plane bound. Scan the clipped edges independently, not the combined
// output raster. Interior windows have a real sample at the first tap.
enum class EmptyCoverage { None, WithinPlane, OutsidePlane };
inline EmptyCoverage empty_coverage(Axis y,Axis x) {
  auto bounds=[](Axis a,int64_t& all_max,int64_t& empty_max) {
    all_max=empty_max=-1;
    const auto edge=ceil_div_positive(a.padding,a.stride);
    const auto tail=(a.input+a.padding-1)/a.stride;
    for(int64_t i=0;i<a.output && i<edge;++i) {
      auto first=first_input(a,i);
      if(first>all_max)all_max=first;
      if(first>=input_end(a,i) && first>empty_max)empty_max=first;
    }
    auto middle=tail<a.output?tail:a.output-1;
    if(middle>=edge) {
      auto first=first_input(a,middle);
      if(first>all_max)all_max=first;
    }
    // An output with an unadjusted start past the input is always empty.
    if(a.output-1>tail) {
      auto first=first_input(a,a.output-1);
      if(first>all_max)all_max=first;
      if(first>empty_max)empty_max=first;
    }
  };
  int64_t max_y,empty_y,max_x,empty_x;
  bounds(y,max_y,empty_y);bounds(x,max_x,empty_x);
  if(empty_y<0 && empty_x<0)return EmptyCoverage::None;
  const auto plane=y.input*x.input;
  if ((empty_y>=0 && empty_y*x.input+max_x>=plane) ||
      (empty_x>=0 && max_y*x.input+empty_x>=plane))return EmptyCoverage::OutsidePlane;
  return EmptyCoverage::WithinPlane;
}
// Bounds for inverse gather. The saved flat index is the final authority;
// no two workers update one input pixel and contributions keep scatter order.
template<class Coord>
inline Coord first_output(AxisGeometry<Coord> a,Coord input) {
  const auto first=input+a.padding-(a.kernel-1)*a.dilation;
  return first>0?ceil_div_positive(first,a.stride):0;
}
template<class Coord>
inline Coord output_end(AxisGeometry<Coord> a,Coord input) {
  const auto end=(input+a.padding)/a.stride+1;
  return end<a.output?end:a.output;
}

inline bool nan(uint16_t bits) { return (bits&0x7fff)>0x7f80; }
inline bool greater(uint16_t a,uint16_t b) {
  if (((a|b)&0x7fff)==0) return false; // both signs of zero tie
  if ((a^b)&0x8000) return !(a&0x8000);
  return a&0x8000?a<b:a>b;
}
struct Maximum {
  uint16_t bits=0xff80;
  int64_t index;
  void consider(uint16_t candidate,int64_t position) {
    if (nan(candidate) || (!nan(bits) && greater(candidate,bits))) {
      bits=candidate;
      index=position;
    }
  }
  uint16_t value() const {return nan(bits)?uint16_t(0x7fc0):bits;}
};
inline uint16_t accumulate(uint16_t current,uint16_t contribution) {
  return fp32_bf16_bits::narrow(exact_float_bits::add(uint32_t(current)<<16,uint32_t(contribution)<<16));
}

// Row providers return the resident stripe row for a given y. The output
// arrays are word-aligned packed pixel-major lanes (not canonical NCHW).
template <class Coord,class InputRows>
void forward_row(AxisGeometry<Coord> y,AxisGeometry<Coord> x,Coord oy,Coord lanes,InputRows input,
                 uint16_t* values,int64_t* indices) {
  const auto y0=first_input(y,oy),y1=input_end(y,oy);
  for(Coord ox=0;ox<x.output;++ox) {
    const auto x0=first_input(x,ox),x1=input_end(x,ox);
    for(Coord c=0;c<lanes;++c) {
      Maximum best{0xff80,int64_t(y0)*x.input+x0};
      for(int64_t iy=y0;iy<y1;iy+=y.dilation) {
        const auto* row=input(iy);
        for(int64_t ix=x0;ix<x1;ix+=x.dilation)
          best.consider(row[ix*lanes+c],iy*x.input+ix);
      }
      values[ox*lanes+c]=best.value();
      if(indices) indices[ox*lanes+c]=best.index;
    }
  }
}

template <class Coord,class GradRows,class IndexRows>
void backward_row(AxisGeometry<Coord> y,AxisGeometry<Coord> x,Coord iy,Coord lanes,GradRows grad,IndexRows indices,uint16_t* values) {
  const auto y0=first_output(y,iy),y1=output_end(y,iy);
  for(Coord ix=0;ix<x.input;++ix) {
    const auto x0=first_output(x,ix),x1=output_end(x,ix);
    const auto position=iy*x.input+ix;
    for(int64_t c=0;c<lanes;++c) {
      uint16_t sum=0;
      for(int64_t oy=y0;oy<y1;++oy) {
        const auto* row=indices(oy);
        for(int64_t ox=x0;ox<x1;++ox) {
          const auto i=ox*lanes+c;
          if(row[i]==position)sum=accumulate(sum,grad(oy)[i]);
        }
      }
      values[ix*lanes+c]=sum;
    }
  }
}
// Fill physical rows in order from one ingress stream. The callback must
// consume exactly one row for each index, even rows that cannot win. The
// row function only sees the last `retained` rows, addressed modulo the ring.
// Emit is responsible for consuming the output slot before its reuse.
template <class Ingress,class Output>
void walk_stripe(Axis y,bool backward,Ingress fill,Output emit) {
  const auto source_rows=backward?y.output:y.input;
  const auto target_rows=backward?y.input:y.output;
  const auto span=(y.kernel-1)*y.dilation;
  const auto ring_size=backward?span/y.stride+1:span+1;
  const auto retained=ring_size<source_rows?ring_size:source_rows;
  int64_t next=0;
  for(int64_t row=0;row<target_rows;++row) {
    const auto end=backward?output_end(y,row):input_end(y,row);
    while(next<end){fill(next%retained);++next;}
    emit(row,retained);
  }
  // Prevent a trailing unused row from pinning an ingress DMA lock.
  while(next<source_rows){fill(next%retained);++next;}
}

// Forward sweep state uses the same comparison and initial index as the
// stripe. An invalid tap must leave both fields unchanged, never compare a
// fabricated zero or -inf as if it were an input sample.
inline void forward_tap(Axis y,Axis x,int64_t oy,int64_t ox,int64_t ky,int64_t kx,
                        int64_t lanes,const uint16_t* input,Maximum* states) {
  const auto iy=oy*y.stride-y.padding+ky*y.dilation;
  const auto ix=ox*x.stride-x.padding+kx*x.dilation;
  if(iy<0 || iy>=y.input || ix<0 || ix>=x.input)return;
  for(int64_t c=0;c<lanes;++c)states[c].consider(input[c],iy*x.input+ix);
}

// For each source pixel, enumerate a rectangular upper bound on inverse
// candidates ordered by (oy,ox). Test the recorded index, not a recomputed
// maximum. Each invocation updates BF16 state exactly once or not at all.
inline void backward_tap(Axis y,Axis x,int64_t iy,int64_t ix,int64_t ky,int64_t kx,
                         int64_t lanes,const uint16_t* grad,const int64_t* indices,uint16_t* states) {
  const auto oy=first_output(y,iy)+ky,ox=first_output(x,ix)+kx;
  if(oy>=output_end(y,iy) || ox>=output_end(x,ix))return;
  for(int64_t c=0;c<lanes;++c)
    if(indices[c]==iy*x.input+ix)states[c]=accumulate(states[c],grad[c]);
}

// Source-side classification for the empty-window map. Its output entries
// must be merged by output ordinal with the ordinary inverse candidates;
// adding the empty contributions in a later pass changes BF16 rounding.
struct EmptyContribution {int64_t ordinal, destination;};
inline bool empty_contribution(Axis y,Axis x,int64_t oy,int64_t ox,EmptyContribution& entry) {
  if (!empty_window(y,x,oy,ox)) return false;
  entry={oy*x.output+ox,nominal_index(y,x,oy,ox)};
  return true;
}

// `empty` contains only entries for `iy*x.input+ix`, sorted by source
// ordinal. The device sweep will merge this side stream with ordinary
// candidates; an empty entry already in the inverse rectangle is consumed
// exactly once. The map must be range-checked before any output is staged.
template <class Read>
uint16_t backward_with_empty(Axis y,Axis x,int64_t iy,int64_t ix,
                            const EmptyContribution* empty,int64_t count,Read read) {
  const int64_t position=iy*x.input+ix;
  uint16_t sum=0;
  int64_t j=0;
  const auto add=[&](int64_t ordinal) {
    const auto candidate=read(ordinal);
    if(candidate.index==position)sum=accumulate(sum,candidate.bits);
  };
  for(auto oy=first_output(y,iy);oy<output_end(y,iy);++oy)
    for(auto ox=first_output(x,ix);ox<output_end(x,ix);++ox) {
      const auto ordinal=oy*x.output+ox;
      while(j<count && empty[j].ordinal<ordinal)add(empty[j++].ordinal);
      if(j<count && empty[j].ordinal==ordinal)++j;
      add(ordinal);
    }
  while(j<count)add(empty[j++].ordinal);
  return sum;
}
} // namespace max_pool_stripe
