#pragma once
#include "dense_linear.h"

namespace dw_logical {
// Destination lanes are word-expanded. Process two adjacent 1024-element G
// chunks per core tile: the on-core transpose reads each valid cell once
// and emits [co][ci]. A fixed physical 64ci tile stays inside one padded
// pixel band, so logical ci has a constant step even with saved folds.
struct DensePanel {
  int64_t source_bf16, target_word, rows, columns, target_pitch, target_step;
  int64_t panels, source_panel_step, target_panel_step;
};

template<class F>
void dense_panels(const dense_linear::WeightLayout& layout, F&& emit) {
  const auto pitch = layout.k;
  const auto column_step = layout.fold ? layout.fold->pixels() : 1;
  for (int64_t co = 0; co < layout.o; co += 32) {
    const auto rows=std::min<int64_t>(32,layout.o-co);
    const auto cell = [&](int64_t ci) { return layout.cell(co, ci).packed_element(); };
    const auto base = co * pitch;
    const int64_t tile_bytes_in_bf16 = dense_state_order::panel_live(co,layout.o_padded,layout.panel_channels())/16*adam_layout::kChunk;
    if (!layout.fold) {
      if (layout.k / 64)
        emit(DensePanel{cell(0),base,rows,64,pitch,1,layout.k/64,tile_bytes_in_bf16,64});
      if (layout.k % 64)
        emit(DensePanel{cell(layout.k/64*64),base+layout.k/64*64,rows,layout.k%64,pitch,1,1,0,0});
    } else {
      // Iteration axis moves through pixels at a constant source stride
      // while target writes one pixel of every participating channel.
      const auto channels = layout.fold->channels();
      const auto tiles = (channels - 1) / 64 + 1;
      for (int64_t tile=0; tile<tiles; ++tile) {
        const auto ci=tile*64;
        emit(DensePanel{cell(ci),base+ci*column_step,rows,std::min<int64_t>(64,channels-ci),pitch,column_step,
                        layout.fold->pixels(),tiles*tile_bytes_in_bf16,1});
      }
    }
  }
}
}  // namespace dw_logical
