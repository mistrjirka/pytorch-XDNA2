#pragma once
#include "adaptive_pool_bits.h"

namespace adaptive_pool_stream_bits {
struct Interval { uint32_t first, end; };

// Forward bins and inverse contributor spans have the same formula with
// source and destination sizes exchanged. For inverse, span lists *pooled*
// coordinates in lexicographic order, exactly as the old forward scatter.
inline Interval span(uint32_t i, uint32_t source, uint32_t destination) {
  const uint64_t a = uint64_t(i) * source;
  const uint64_t b = (uint64_t(i) + 1) * source;
  return {uint32_t(a / destination), uint32_t(b / destination + (b % destination != 0))};
}

// The source row touches this contiguous range of destination rows. Only
// its end bins can include other source rows (an interior bin starts and
// ends strictly inside this source row). Thus a sweep uses at most three
// accumulators, and at most the last one can carry to the next source row.
struct RowTargets { Interval head, same, tail; };
inline RowTargets row_targets(uint32_t y, uint32_t source, uint32_t destination) {
  const auto mapped = span(y, destination, source);
  const auto first = span(mapped.first, source, destination);
  const auto last = span(mapped.end - 1, source, destination);
  const uint32_t middle_start = mapped.first + uint32_t(first.end - first.first > 1);
  const uint32_t middle_end = mapped.end - uint32_t(mapped.end > middle_start && last.end - last.first > 1);
  return {{mapped.first, middle_start}, {middle_start, middle_end}, {middle_end, mapped.end}};
}

// One row step; callers retain the accumulator across all source rows in
// this destination y bin. BF16 backward rounds each divide and each add,
// while forward keeps FP32 across both axes. No per-term controls are read.
template<class Word, class Divide>
inline void segment(const Word* source, uint32_t* running, uint32_t source_x0, uint32_t source_x1,
                uint32_t destination_x0, uint32_t width, uint32_t lanes,
                uint32_t in_h, uint32_t in_w, uint32_t out_h, uint32_t out_w,
                uint32_t source_y, bool backward, Divide divide) {
  const auto yspan = backward ? span(source_y, in_h, out_h) : Interval{0, 0};
  const auto source_w = backward ? out_w : in_w;
  const auto destination_w = backward ? in_w : out_w;
  for (uint32_t local = 0; local < width; ++local) {
    const auto xp = span(destination_x0 + local, source_w, destination_w);
    const uint32_t first = xp.first > source_x0 ? xp.first : source_x0;
    const uint32_t end = xp.end < source_x1 ? xp.end : source_x1;
    for (uint32_t x = first; x < end; ++x) {
      const auto xspan = backward ? span(x, in_w, out_w) : Interval{0, 0};
      auto* acc = running + local * lanes;
      const auto* px = source + (x - source_x0) * lanes;
      for (uint32_t c = 0; c < lanes; ++c) {
        if constexpr (sizeof(Word) == 2) {
          if (backward) {
            const auto first = adaptive_pool_bits::bf16(divide(uint32_t(px[c]) << 16, yspan.end - yspan.first));
            const auto second = adaptive_pool_bits::bf16(divide(uint32_t(first) << 16, xspan.end - xspan.first));
            acc[c] = uint32_t(adaptive_pool_bits::plus(uint16_t(acc[c] >> 16), second)) << 16;
          } else {
            acc[c] = adaptive_pool_bits::add(acc[c], uint32_t(px[c]) << 16);
          }
        } else {
          const uint32_t value = backward ? divide(divide(px[c], yspan.end - yspan.first), xspan.end - xspan.first) : px[c];
          acc[c] = adaptive_pool_bits::add(acc[c], value);
        }
      }
    }
  }
}

template<class Word, class Divide>
inline void row(const Word* source, uint32_t* running, uint32_t source_x0,
                uint32_t destination_x0, uint32_t width, uint32_t lanes,
                uint32_t in_h, uint32_t in_w, uint32_t out_h, uint32_t out_w,
                uint32_t source_y, bool backward, Divide divide) {
  segment(source, running, source_x0, backward ? out_w : in_w, destination_x0, width,
          lanes, in_h, in_w, out_h, out_w, source_y, backward, divide);
}

template<class Word, class Divide>
inline void finish(const uint32_t* running, Word* output, uint32_t destination_y, uint32_t destination_x0,
                   uint32_t width, uint32_t lanes, uint32_t in_h, uint32_t in_w,
                   uint32_t out_h, uint32_t out_w, bool backward, Divide divide) {
  const auto yp = backward ? Interval{0, 0} : span(destination_y, in_h, out_h);
  for (uint32_t x = 0; x < width; ++x) {
    const auto xp = backward ? Interval{0, 0} : span(destination_x0 + x, in_w, out_w);
    for (uint32_t c = 0; c < lanes; ++c) {
      const auto at = x * lanes + c;
      const auto v = backward ? running[at] : divide(divide(running[at], yp.end - yp.first), xp.end - xp.first);
      if constexpr (sizeof(Word) == 2) output[at] = adaptive_pool_bits::bf16(v);
      else output[at] = v;
    }
  }
}
}  // namespace adaptive_pool_stream_bits
