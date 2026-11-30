#pragma once
#include <algorithm>
#include <cstdint>

namespace dense_state_order {
constexpr int64_t kStateWords=2560, kShimStride=(1<<20)-1;
constexpr int64_t kPanelMax=(kShimStride/(12*4*kStateWords))*128;
inline int64_t panel_channels(int64_t fold_pitch=0) {
  const auto jump=std::max<int64_t>(12,fold_pitch/16);
  return std::max<int64_t>(128,std::min<int64_t>(kPanelMax,(kShimStride/(jump*4*kStateWords))*128));
}
inline int64_t panel_live(int64_t co,int64_t padded_out,int64_t width) {
  return std::min(width,padded_out-co/width*width);
}
inline int64_t chunk(int64_t co,int64_t ci,int64_t padded_in,int64_t padded_out,int64_t width) {
  const auto start=co/width*width;
  return start/128*(padded_in/64)*8+ci/64*(panel_live(co,padded_out,width)/16)+(co-start)/32*2+ci/32%2;
}
}
