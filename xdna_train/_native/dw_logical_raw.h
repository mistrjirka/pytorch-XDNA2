#pragma once
#include "raw_gradient_layout.h"

namespace dw_logical {
struct RawPanel {
  int64_t source_f32, target_word, output_channels, input_channels;
  int64_t source_ci_step, target_ci_step, target_co_step;
};

// A raw dW output lane is already one 32-bit word, so no AIE numerical
// conversion is needed until compaction. A source co8 block is contiguous;
// a target co8 block is a fixed pitch. Split each logical input axis at
// actual pass/tap or microtile discontinuities, not individual DMA words.
template<class F>
void raw_panels(const raw_gradient_layout::Source& source, F&& emit) {
  const auto& w = source.gradient;
  const int64_t nt = w.kernel() * w.kernel(), co_pitch = w.cin * nt;
  for (int64_t co = 0; co < w.cout; co += 8) {
    const auto outputs = std::min<int64_t>(8, w.cout - co);
    for (int64_t t = 0; t < nt; ++t) {
      const auto src = [&](int64_t ci) {
        return int64_t(source.word(co * co_pitch + ci * nt + t) / 2);
      };
      for (int64_t ci = 0; ci < w.cin;) {
        const auto source_first = src(ci);
        const auto delta = ci + 1 < w.cin ? src(ci + 1) - source_first : 0;
        int64_t n = 1;
        // The pinned shim encodes only positive counted strides. Prefer the
        // source co8 axis over materializing any per-cell index payload.
        if (delta > 0 && delta < (int64_t(1) << 20)) {
          while (ci+n < w.cin && n < 1023 && src(ci+n)-source_first==n*delta) ++n;
        }
        emit(RawPanel{source_first,co*co_pitch+ci*nt+t,outputs,n,n>1?delta:1,nt,co_pitch});
        ci += n;
      }
    }
  }
}
}  // namespace dw_logical
