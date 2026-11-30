#define XDNA_FLOAT_FRAME_FAMILY 2
#define FLOAT_SIGMOID_VECTOR 1
#include "float_loss_frame.h"
// Sigmoid/log-sigmoid map entry. Same frame layouts and ABI as the scalar
// float_elementwise entry; only this translation unit defines
// FLOAT_SIGMOID_VECTOR, so images without sigmoid modes do not pay the
// vector exp/log1p/divide code size (whole-step selection stability).
extern "C" void float_sigmoid_frame(const uint8_t* __restrict input, uint8_t* __restrict output) {
  float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(input), reinterpret_cast<uint32_t*>(output));
}
