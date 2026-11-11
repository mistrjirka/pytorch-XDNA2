#pragma once
#include <stdint.h>
#include "unary_tile_geometry.h"

namespace channel_placement {
struct Range { unsigned source, destination, count; };
inline bool valid(Range range, unsigned columns) {
  return (columns == 64 || columns == 128) && range.count &&
      range.source < columns && range.destination < columns &&
      range.count <= columns - range.source && range.count <= columns - range.destination;
}
// The producer and its disjoint 512-value output slot share no storage.
// Narrow halves name different pixel groups, not consecutive channel bands.
inline bool copy_part(const uint16_t* tile, uint16_t* part, Range range, unsigned columns,
                      unsigned ordinal, unary_tile::Pixels pixels) {
  if (!tile || !part || !valid(range, columns) || ordinal >= 16) return false;
  const bool narrow = columns == 64;
  const unsigned half = ordinal / 8;
  const unsigned first_row = (ordinal % 8) * 8;
  #pragma clang loop unroll(disable)
  for (unsigned at = 0; at < 512; ++at) {
    const unsigned row = first_row + at / 64;
    const unsigned column = (narrow ? 0 : half * 64) + at % 64;
    const bool mapped = pixels.contains(row) && column >= range.destination &&
        column - range.destination < range.count;
    if (mapped) {
      const unsigned input = range.source + column - range.destination;
      part[at] = tile[unary_tile::offset(narrow ? half : input / 64, row, input % 64)];
    } else {
      part[at] = 0;
    }
  }
  return true;
}
}  // namespace channel_placement
