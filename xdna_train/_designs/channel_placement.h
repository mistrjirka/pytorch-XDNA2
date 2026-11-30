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

// A second channel block arrives through the existing saved-window port.
// Select source bits, never add two partial BF16 values (NaNs and -0 matter).
inline bool copy_span_part(const uint16_t* tile, const uint16_t* next, uint16_t* part,
                           unsigned first, unsigned count, unsigned window_rows,
                           unsigned ordinal, unary_tile::Pixels pixels) {
  if (!tile || !next || !part || first >= 128 || !count || count > 128 ||
      first + count <= 128 || window_rows < 128 || window_rows % 2 || ordinal >= 16) return false;
  const unsigned half = ordinal / 8, first_row = ordinal % 8 * 8;
  #pragma clang loop unroll(disable)
  for (unsigned at = 0; at < 512; ++at) {
    const unsigned row = first_row + at / 64, column = half * 64 + at % 64;
    uint16_t bits = 0;
    if (pixels.contains(row) && column < count) {
      const unsigned input = first + column;
      if (input < 128) bits = tile[unary_tile::offset(input / 64, row, input % 64)];
      else {
        const unsigned local = input - 128, channel = local % 64;
        bits = next[(channel / 8) * window_rows * 8 + (local / 64 * (window_rows / 2) + row) * 8 + channel % 8];
      }
    }
    part[at] = bits;
  }
  return true;
}

// Preserve the previous destination outside the assignment. The saved port
// carries its aligned128-wide rows, not a partial alias or an arithmetic sum.
// An empty range retains that whole plane without reading the producer tile.
inline bool replace_part(const uint16_t* tile, const uint16_t* previous, uint16_t* part,
                         Range range, unsigned previous_channels, unsigned window_rows, unsigned ordinal,
                         unary_tile::Pixels pixels) {
  if (!previous || !part || !previous_channels || previous_channels > 128 ||
      window_rows < 128 || window_rows % 2 || ordinal >= 16 ||
      (range.count ? !tile || !valid(range, 128) || range.destination >= previous_channels ||
          range.count > previous_channels - range.destination : range.source || range.destination)) return false;
  const unsigned half = ordinal / 8, first_row = ordinal % 8 * 8;
  #pragma clang loop unroll(disable)
  for (unsigned at = 0; at < 512; ++at) {
    const unsigned row = first_row + at / 64, column = half * 64 + at % 64;
    uint16_t bits = 0;
    if (pixels.contains(row) && column < previous_channels) {
      if (column >= range.destination && column - range.destination < range.count) {
        const unsigned input = range.source + column - range.destination;
        bits = tile[unary_tile::offset(input / 64, row, input % 64)];
      } else {
        const unsigned channel = column % 64;
        bits = previous[(channel / 8) * window_rows * 8 +
            (half * (window_rows / 2) + row) * 8 + channel % 8];
      }
    }
    part[at] = bits;
  }
  return true;
}

// Scalar conversion belongs to the framework boundary. Integer rendering
// preserves subnormals, signed zero and NaN payloads without float arithmetic.
inline bool fill_part(uint16_t* part, uint16_t bits, unsigned channels, unsigned columns,
                      unsigned ordinal, unary_tile::Pixels pixels) {
  if (!part || (columns != 64 && columns != 128) || !channels || channels > columns || ordinal >= 16)
    return false;
  const unsigned half = ordinal / 8;
  const unsigned first_row = ordinal % 8 * 8;
  #pragma clang loop unroll(disable)
  for (unsigned at = 0; at < 512; ++at) {
    const unsigned row = first_row + at / 64;
    const unsigned channel = (columns == 64 ? 0 : half * 64) + at % 64;
    part[at] = pixels.contains(row) && channel < channels ? bits : uint16_t(0);
  }
  return true;
}
}  // namespace channel_placement
