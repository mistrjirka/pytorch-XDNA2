#pragma once
#include "row_copy.h"

namespace adaptive_pool {
// Geometry-only production plan. No list of bins or contributions resides on
// the host. The worker retains three carry rows of at most 16 * 128 FP32 lanes.
struct SweepPlan {
  std::array<int64_t,4> input, pooled;
  bool backward;
  SweepPlan(std::array<int64_t,4> shape,int64_t height,int64_t width,bool back)
      :input(shape),pooled{shape[0],shape[1],height,width},backward(back) {
    for (const auto& dims : {input, pooled}) {
      int64_t cells = 1;
      for (auto n : dims) {
        if (n <= 0 || n > INT32_MAX) throw std::invalid_argument("adaptive extent exceeds the i32 worker ABI");
        cells = adam_layout::layout_product(cells, n);
      }
      (void)adam_layout::layout_product(cells, 4);
    }
  }
  const auto& source_shape() const { return backward ? pooled : input; }
  const auto& output_shape() const { return backward ? input : pooled; }
  struct Raster {
    int64_t base, pitch, sample, plane, lanes;
    static Raster rows(const window_inputs::RowStorage& storage,const std::array<int64_t,4>& s) {
      using adam_layout::layout_product;
      using adam_layout::layout_sum;
      const auto origin = row_copy::pixel(storage, s, 0, 0, 0, 0);
      const auto pitch = layout_product(layout_product(storage.wp, storage.row_stride), 2);
      const Raster r{origin,pitch,layout_product(layout_sum(s[2],2),pitch),
                     layout_product(storage.block_stride,2),storage.row_stride};
      if (r.extent(s,2) > storage.bytes) throw std::invalid_argument("adaptive sweep source/output extent exceeds its BO");
      return r;
    }
    static Raster nchw(const std::array<int64_t,4>& s) {
      const auto pitch = adam_layout::layout_product(s[3],4);
      const auto plane = adam_layout::layout_product(s[2],pitch);
      return {0,pitch,adam_layout::layout_product(s[1],plane),plane,1};
    }
    uint64_t extent(const std::array<int64_t,4>& s, int64_t bytes) const {
      using adam_layout::layout_product;
      using adam_layout::layout_sum;
      if (s[1] > lanes && !plane) throw std::invalid_argument("adaptive sweep missing channel planes");
      return layout_sum(base,layout_sum(layout_product(s[0]-1,sample),
          layout_sum(layout_product((s[1]-1)/lanes,plane),
              layout_sum(layout_product(s[2]-1,pitch),layout_product(layout_product(s[3],lanes),bytes)))));
    }
  };
  struct Stream {
    std::string descriptor;
    std::string key() const { return "s"+descriptor; }
    std::string args() const { return "--sweep "+descriptor; }
  };
  Stream stream(const Raster& from, const Raster& to, bool fp32) const {
    if (from.lanes != to.lanes || (fp32 ? from.lanes!=1 : (from.lanes!=64 && from.lanes!=128)))
      throw std::invalid_argument("adaptive sweeps need identical input and output lane widths");
    std::string out;
    for (int64_t v : {input[0],input[1],input[2],input[3],pooled[2],pooled[3],
                      int64_t(backward)+2*int64_t(fp32),from.lanes,from.base,from.pitch,from.sample,from.plane,
                      to.base,to.pitch,to.sample,to.plane}) {
      if (!out.empty()) out += 'x';
      out += std::to_string(v);
    }
    return {std::move(out)};
  }
};
} // namespace adaptive_pool
