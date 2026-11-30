#define XDNA_FLOAT_FRAME_FAMILY 1
#include "float_loss_frame.h"
extern "C" void float_bn_frame_kernel(const uint8_t* __restrict input,uint8_t* __restrict output) {
  float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(input),reinterpret_cast<uint32_t*>(output));
}

extern "C" void float_bn_tracked_kernel(const uint8_t* stats,const uint8_t* state,uint8_t* result,
    uint32_t channels,uint32_t samples,uint32_t momentum) {
  const auto* partial=reinterpret_cast<const uint32_t*>(stats);
  const auto* running=reinterpret_cast<const uint16_t*>(state);
  auto* updated=reinterpret_cast<uint16_t*>(result);
  for(unsigned c=0;c<channels;++c) {
    uint32_t sum[32],square[32];
    // The ingress preserves the original producer-core order, but sends
    // only this worker's channels (one or two whole BF16 words).
    for(unsigned core=0;core<32;++core) {
      sum[core]=partial[2*core*channels+c];
      square[core]=partial[(2*core+1)*channels+c];
    }
    bn_stats_bits::result s;
    bn_running_blend_bits::result next;
    if (bn_stats_bits::compute(sum,square,samples,s,true) &&
        bn_running_blend_bits::blend(s.mean_bf16,s.variance_bf16,running[c],running[channels+c],
                                     samples,uint16_t(momentum),next)) {
      updated[c]=next.mean; updated[channels+c]=next.variance;
    } else {
      updated[c]=running[c]; updated[channels+c]=running[channels+c];
    }
  }
}
