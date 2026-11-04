#include "unary_export_packet.h"
#include <stdint.h>

// Fixture controls only. The production fragment does not own new RTP words.
extern "C" void unary_export_controls(const volatile int32_t* parameters, int32_t* controls) {
  for (unsigned i = 0; i < 3; ++i) controls[i] = parameters[i];
  controls[3] = parameters[unary_export_packet::header_word + 8];
}
