#include "../xdna_train/_native/bn_tracked_plan.h"
#include <cassert>
#include <cstring>
#include <cstdio>

extern "C" void float_bn_frame_kernel(const uint8_t*,uint8_t*);
extern "C" void float_bn_tracked_kernel(const uint8_t*,const uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t);

static void apply(const row_copy::Plan& p, const std::vector<uint8_t>& source, std::vector<uint8_t>& target) {
  assert(source.size() == p.source_bytes && target.size() == p.target_bytes);
  for (const auto& r : p.copies)
    for (int64_t i = 0; i < r.count; ++i)
      std::memcpy(target.data() + r.target + i * r.target_step,
                  source.data() + r.source + i * r.source_step, r.width);
}
static uint32_t get(const std::vector<uint8_t>& v, size_t offset) {
  uint32_t x; std::memcpy(&x, v.data() + offset, 4); return x;
}
static void put(std::vector<uint8_t>& v, size_t offset, uint32_t x) {
  std::memcpy(v.data() + offset, &x, 4);
}
int main() {
  constexpr size_t n = 128, slab = 64 * n * 2, stats_bytes = (2048 + 64) * n * 2;
  for (size_t channels : {2u, 30u, 32u, 62u, 64u, 66u, 126u, 128u}) {
    auto p = bn_tracked_plan::make(channels, n, stats_bytes, 47, 0x3dcc);
    const bn_tracked_plan::Direct direct(channels,n,stats_bytes,47,0x3dcc);
    assert(direct.key()=="tracked"+std::to_string(channels)+"x47x15820");
    std::vector<uint8_t> stats(stats_bytes, 0xcc), frames(p.tasks * fp32_fold::frame, 0xa5);
    // Populate precisely as read_sums interprets the physical BF16 words.
    for (size_t core = 0; core < 32; ++core)
      for (size_t square = 0; square < 2; ++square)
        for (size_t ch = 0; ch < channels; ++ch) {
          const size_t e = 2 * (square * 128 + ch);
          const size_t offset = core * slab + 2 * (((e % 64) / 8) * n + (e / 64) * 8 + e % 8);
          put(stats, offset, uint32_t(0x10000000 + square * 0x100000 + ch * 0x100 + core));
        }
    apply(p.statistics, stats, frames);
    for (size_t task = 0; task < p.tasks; ++task) {
      const auto* h = p.controls.data() + task * fp32_fold::frame / 4;
      assert(h[0] == 7 && h[1] == 2 && h[2] == 0 && h[3] == 47 && h[4] == 0x3dcc);
      for (size_t square = 0; square < 2; ++square)
        for (size_t c = 0; c < 2; ++c)
          for (size_t core = 0; core < 32; ++core)
            assert(get(frames, task * fp32_fold::frame + 4 * (64 + square * 64 + c * 32 + core)) ==
                   0x10000000 + square * 0x100000 + (task * 2 + c) * 0x100 + core);
    }
    std::vector<uint8_t> mean(channels * 2), variance(channels * 2);
    for (size_t i = 0; i < p.tasks; ++i) { put(mean, 4*i, 0x1000 + i); put(variance, 4*i, 0x2000 + i); }
    apply(p.mean, mean, frames); apply(p.variance, variance, frames);
    std::vector<uint8_t> updated(channels*4);
    const size_t quads=channels>64?channels/2-32:0;
    for(size_t c=0;c<channels;) {
      const size_t width=c<4*quads?4:2;
      std::vector<uint8_t> compact(32*2*width*4),running(4*width),result(4*width);
      const size_t offset=256*(c/4%8)+16*(c/32)+4*(c%4);
      for(size_t core=0;core<32;++core)for(size_t square=0;square<2;++square)
        std::memcpy(compact.data()+(core*2+square)*width*4,stats.data()+core*slab+offset+square*64,width*4);
      std::memcpy(running.data(),mean.data()+2*c,2*width);
      std::memcpy(running.data()+2*width,variance.data()+2*c,2*width);
      float_bn_tracked_kernel(compact.data(),running.data(),result.data(),width,direct.samples,direct.momentum);
      std::memcpy(updated.data()+2*c,result.data(),2*width);
      std::memcpy(updated.data()+channels*2+2*c,result.data()+2*width,2*width);
      c+=width;
    }
    for (size_t i = 0; i < p.tasks; ++i) {
      auto* frame=frames.data()+i*fp32_fold::frame;
      std::memcpy(frame,p.controls.data()+i*fp32_fold::frame/4,32);
      std::vector<uint8_t> reference(1024);
      float_bn_frame_kernel(frame,reference.data());
      assert(get(reference,0)==get(updated,4*i));
      assert(get(reference,4)==get(updated,channels*2+4*i));
      assert(get(frames, i * fp32_fold::frame + 32) == 0x1000 + i);
      assert(get(frames, i * fp32_fold::frame + 36) == 0x2000 + i);
      put(frames, i * fp32_fold::frame, 0x3000 + i);
      put(frames, i * fp32_fold::frame + 4, 0x4000 + i);
    }
    std::vector<uint8_t> out_mean(channels * 2), out_variance(channels * 2);
    apply(p.mean_result, frames, out_mean); apply(p.variance_result, frames, out_variance);
    for (size_t i = 0; i < p.tasks; ++i) {
      assert(get(out_mean, 4*i) == 0x3000 + i);
      assert(get(out_variance, 4*i) == 0x4000 + i);
    }
  }
  for(size_t channels : {size_t(0),size_t(1),size_t(33),size_t(129),size_t(130)}) {
    bool rejected=false;try { (void)bn_tracked_plan::make(channels,n,stats_bytes,47,0); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  bool rejected = false;
  try { (void)bn_tracked_plan::make(64, n, slab * 31, 47, 0); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  std::puts("tracked BN gather contract passed");
}
