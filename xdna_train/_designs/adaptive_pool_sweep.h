#pragma once
#include "adaptive_pool_stream_bits.h"

namespace adaptive_pool_stream_bits {
constexpr uint32_t strip_width = 16, max_lanes = 128, carry_values = strip_width * max_lanes;
struct Sweep {
  // A one-row lookbehind is represented by the unfinished accumulator, not
  // by a copy of the source row. Even one-bin stripes can be arbitrarily wide.
  uint32_t sums[3][carry_values];
  uint32_t sh, sw, dh, dw, ih, iw, oh, ow, x0, width, lanes, valid, flags;
  uint32_t sy, sx, sx0, dst_y, dst_x, saved_y, saved_slot;
  uint32_t head_slot, same_slot, tail_slot;
  RowTargets targets;

  void clear(uint32_t slot) {
    for (uint32_t i = 0; i < width * lanes; ++i) sums[slot][i] = 0;
  }
  void init(uint32_t in_h, uint32_t in_w, uint32_t out_h, uint32_t out_w,
            uint32_t first, uint32_t n, uint32_t channels, uint32_t mode, uint32_t valid_channels) {
    ih=in_h; iw=in_w; oh=out_h; ow=out_w;
    sh=mode&1 ? oh : ih; sw=mode&1 ? ow : iw;
    dh=mode&1 ? ih : oh; dw=mode&1 ? iw : ow;
    x0=first; width=n; lanes=channels; flags=mode; valid=valid_channels;
    sx0=span(x0,sw,dw).first;
    sy=dst_y=dst_x=0;
    saved_y=UINT32_MAX; saved_slot=0;
  }
  void begin() {
    targets=row_targets(sy,sh,dh);
    sx=sx0;
    head_slot=saved_slot; same_slot=(saved_slot+1)%3; tail_slot=(saved_slot+2)%3;
    if (saved_y != targets.head.first) clear(head_slot);
    if (targets.same.first != targets.same.end) clear(same_slot);
    if (targets.tail.first != targets.tail.end) clear(tail_slot);
  }
  template<class Word,class Divide> void pull(const Word* source, Divide divide) {
    // Rows arrive from the DMA in full source order. A pixel is the minimum
    // aligned segment (BF16 raster lanes ≥64, Float NCHW lane = 1).
    const auto hit=span(sx,dw,sw);
    const auto first=hit.first>x0 ? hit.first : x0;
    const auto end=hit.end<x0+width ? hit.end : x0+width;
    const auto add = [&](Interval a, uint32_t slot) {
      if (a.first!=a.end && first<end)
        segment(source,sums[slot]+(first-x0)*lanes,sx,sx+1,first,end-first,lanes,ih,iw,oh,ow,sy,flags&1,divide);
    };
    add(targets.head,head_slot); add(targets.same,same_slot); add(targets.tail,tail_slot);
    ++sx;
  }
  template<class Word,class Divide> void push(Word* output, Divide divide) {
    const auto slot=dst_y<targets.head.end ? head_slot : dst_y<targets.same.end ? same_slot : tail_slot;
    finish(sums[slot]+dst_x*lanes,output,dst_y,x0+dst_x,1,lanes,ih,iw,oh,ow,flags&1,divide);
    for (uint32_t c=valid;c<lanes;++c) output[c]=0;
    if (++dst_x==width) { dst_x=0; ++dst_y; }
  }
  void end() {
    saved_y=UINT32_MAX;
    const uint32_t last=targets.tail.end-1;
    if (span(last,sh,dh).end>sy+1) {
      saved_y=last;
      saved_slot=last<targets.head.end ? head_slot : tail_slot;
    }
    ++sy;
  }
};
static_assert(sizeof(Sweep)<25*1024, "adaptive carry exceeds the per-core reservation");
} // namespace adaptive_pool_stream_bits
