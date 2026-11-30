#pragma once
#include "fp32_bf16_bits.h"

namespace dw_logical_words {
// Scratch has one owned 32-bit word per logical value. Compact pairs
// together so an odd row, tile boundary, or final lane never writes a DMA
// halfword independently. Dense stores its original BF16 bits in low 16.
inline void compact(const uint32_t* src, uint32_t* dst, uint32_t count, bool fp32) {
  const auto lane = [fp32](uint32_t bits) {
    return fp32 ? fp32_bf16_bits::narrow(bits) : uint16_t(bits);
  };
  const uint32_t pairs=count/2+(count&1);
  for (uint32_t p=0; p<pairs; ++p) {
    const uint32_t i=2*p;
    const uint32_t lower=lane(src[i]);
    const uint32_t upper=i+1<count ? lane(src[i+1]) : 0;
    dst[p]=lower|(upper<<16);
  }
}

// Co-major, ci-minor output of one complete physical dense tile. DMA
// targets only the active rectangle, not padded rows/columns. Projection
// is arithmetic on the affine destination, not a per-cell gather table.
inline void widen_dense_tile(const uint16_t* src, uint32_t* dst) {
  for (unsigned co = 0; co < 32; ++co)
    for (unsigned ci = 0; ci < 64; ++ci) {
      const auto half = ci / 32;
      const auto lane = (((ci % 32 / 8) * 4 + co / 8) * 8 + ci % 8) * 8 + co % 8;
      dst[co * 64 + ci] = src[half * 1024 + lane];
    }
}
}  // namespace dw_logical_words
