#include "float_loss_bits.h"
#include "adaptive_pool_sweep.h"

#ifndef POOL_FRAME_ONLY
using adaptive_pool_stream_bits::Sweep;
static const auto pool_divide = [](uint32_t value, uint32_t n) { return float_loss_bits::divide_integer(value,n); };

extern "C" void adaptive_sweep_init(Sweep* state,uint32_t ih,uint32_t iw,uint32_t oh,uint32_t ow,
                                    uint32_t x0,uint32_t width,uint32_t lanes,uint32_t mode,uint32_t valid) {
  state->init(ih,iw,oh,ow,x0,width,lanes,mode,valid);
}
extern "C" void adaptive_sweep_begin(Sweep* state) { state->begin(); }
extern "C" void adaptive_sweep_end(Sweep* state) { state->end(); }
extern "C" void adaptive_sweep_pull(Sweep* state,const uint8_t* input) {
  if (state->flags&2) state->pull(reinterpret_cast<const uint32_t*>(input),pool_divide);
  else state->pull(reinterpret_cast<const uint16_t*>(input),pool_divide);
}
extern "C" void adaptive_sweep_push(Sweep* state,uint8_t* output) {
  if (state->flags&2) state->push(reinterpret_cast<uint32_t*>(output),pool_divide);
  else state->push(reinterpret_cast<uint16_t*>(output),pool_divide);
}
#endif
#ifndef POOL_SWEEP_ONLY
extern "C" void adaptive_pool_frame(const uint8_t* __restrict input,uint8_t* __restrict output) {
  adaptive_pool_bits::evaluate(reinterpret_cast<const uint16_t*>(input),reinterpret_cast<uint16_t*>(output),
                               [](uint32_t value,unsigned extent) {
                                 return float_loss_bits::divide_integer(value,extent);
                               });
}
#endif
