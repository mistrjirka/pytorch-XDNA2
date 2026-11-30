#define XDNA_FLOAT_FRAME_FAMILY 2
#include "float_loss_frame.h"
extern "C" void float_elementwise_frame_kernel(const uint8_t* __restrict input,uint8_t* __restrict output) {
  float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(input),reinterpret_cast<uint32_t*>(output));
}

extern "C" void float_elementwise_div_fill(const uint32_t* input, uint32_t* output, uint32_t count) {
  const uint32_t quotient = float_loss_bits::divide_integer(input[0], count);
  for (unsigned i = 0; i < 256; ++i) output[i] = quotient;
}
