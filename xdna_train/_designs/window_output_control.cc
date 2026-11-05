#include "unary_export_packet.h"

// The host validates tag/count before upload. Volatile loads keep packet reads
// after the acquired B slot, rather than hoist them across the dispatch gate.
extern "C" void window_output_control(const void* parameters, int32_t* control) {
  const auto* object = static_cast<const volatile uint32_t*>(parameters);
  const uint32_t kind = object[unary_export_packet::header_word + 7];
  control[0] = kind == 0;
  control[1] = kind == unary_export_packet::tag;
  control[2] = control[1] ? int32_t(object[unary_export_packet::header_word + 8]) : 0;
  // Word three belongs to the producer's tile counter.
  control[4] = control[1] ? int32_t(object[unary_export_packet::saved_word]) : 0;
}
