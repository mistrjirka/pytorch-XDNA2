#pragma once
#include <stdint.h>

namespace halfword_bits {
// aligned points to the start of the word envelope; index is in BF16 lanes.
inline uint16_t read(const uint16_t* aligned, unsigned index) {
  return aligned[index];
}

// The offset and length of a word envelope, in BF16 elements / bytes.
constexpr unsigned lane(unsigned origin) { return origin & 1; }
constexpr unsigned bytes(unsigned origin, unsigned count) {
  return count ? ((lane(origin) + count + 1) / 2) * 4 : 0;
}
}  // namespace halfword_bits
