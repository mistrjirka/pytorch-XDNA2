#include "dw_logical_words.h"

extern "C" void dw_project_dense_slab(const uint16_t* in, uint32_t* out) {
  dw_logical_words::widen_dense_tile(in, out);
}

extern "C" void dw_project_compact_slab(const uint32_t* in, uint32_t* out, uint32_t count) {
  dw_logical_words::compact(in, out, count, false);
}
