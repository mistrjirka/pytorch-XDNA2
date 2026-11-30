#pragma once
#include "fp32_fold.h"

namespace bn_tracked_plan {
struct Direct {
  size_t channels;
  uint32_t samples;
  uint16_t momentum;
  static constexpr size_t stats_extent=31*16384+7*256+128;
  Direct(size_t c,size_t row_words,size_t stats_bytes,uint32_t n,uint16_t m)
      :channels(c),samples(n),momentum(m) {
    if (!c || c>128 || (c&1) || row_words!=128 || stats_bytes<stats_extent || !n || n>(1u<<20))
      throw std::invalid_argument("unsupported tracked BatchNorm statistics geometry");
  }
  std::string descriptor()const{return std::to_string(channels)+"x"+std::to_string(samples)+"x"+std::to_string(momentum);}
  std::string key()const{return "tracked"+descriptor();}
  std::string args()const{return "--tracked-bn "+descriptor();}
};
// One frame handles two adjacent channels, so every running-stat transfer is
// a whole word. The input statistics are the actual 32-core conv stats BO.
struct Plan {
  size_t tasks;
  std::vector<uint32_t> controls;
  row_copy::Plan statistics, mean, variance, mean_result, variance_result;
  std::string key()const{return "n"+std::to_string(tasks);}
  std::string args()const{return "--tasks "+std::to_string(tasks);}
};
inline Plan make(size_t channels, size_t row_words, size_t statistics_bytes,
                 uint32_t samples, uint16_t momentum) {
  if (!channels || channels > 128 || (channels & 1) || row_words != 128 || !samples || samples > (1u << 20))
    throw std::invalid_argument("unsupported tracked BatchNorm frame");
  const size_t tasks = channels / 2, frame = fp32_fold::frame;
  Plan p{tasks, std::vector<uint32_t>(tasks * frame / 4, 0),
         {statistics_bytes, tasks * frame, {}}, {channels * 2, tasks * frame, {}},
         {channels * 2, tasks * frame, {}}, {tasks * frame, channels * 2, {}},
         {tasks * frame, channels * 2, {}}};
  for (size_t task = 0; task < tasks; ++task) {
    auto* h = p.controls.data() + task * frame / 4;
    h[0] = 7; h[1] = 2; h[3] = samples; h[4] = momentum;
    for (size_t channel = 0; channel < 2; ++channel)
      for (size_t square = 0; square < 2; ++square) {
        // read_sums reads BF16 word e at ((e%64)/8)*kN+(e/64)*8+e%8.
        // Each FP32 value uses the consecutive e and e+1 words.
        const size_t e = 2 * (square * 128 + task * 2 + channel);
        const size_t source = 2 * (((e % 64) / 8) * row_words + (e / 64) * 8 + e % 8);
        const size_t target = task * frame + 4 * (64 + square * 64 + channel * 32);
        p.statistics.add(source, target, 4, 32, 64 * row_words * 2, 4);
      }
    p.mean.add(task * 4, task * frame + 8 * 4, 4, 1, 4, 4);
    p.variance.add(task * 4, task * frame + 9 * 4, 4, 1, 4, 4);
    p.mean_result.add(task * frame, task * 4, 4, 1, 4, 4);
    p.variance_result.add(task * frame + 4, task * 4, 4, 1, 4, 4);
  }
  return p;
}
} // namespace bn_tracked_plan
