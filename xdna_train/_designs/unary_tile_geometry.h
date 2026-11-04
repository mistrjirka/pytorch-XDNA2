#pragma once
#include <stdint.h>

namespace unary_tile {
// Existing window tile: [half][row-block][channel-block][row][channel].
inline unsigned offset(unsigned half, unsigned row, unsigned channel) {
  return half * 4096 + (row / 8 * 8 + channel / 8) * 64 + row % 8 * 8 + channel % 8;
}
struct Geometry { uint32_t width, image_extent, total_extent, first_row; };
struct Pixels {
  uint32_t low, high;
  bool contains(unsigned row) const {
    return ((row < 32 ? low : high) >> (row & 31)) & 1U;
  }
};
// Narrow halves hold different pixel groups. Wide halves hold channel halves
// at the same pixels. The producer supplies the group and core positions.
inline Pixels pixels(Geometry geometry, uint32_t group, uint32_t core_row, uint32_t group_rows) {
  uint32_t q = geometry.first_row + group * group_rows + core_row + geometry.width + 1;
  const uint32_t height = geometry.image_extent / geometry.width;
  const uint32_t in_image = q % geometry.image_extent;
  uint32_t y = in_image / geometry.width, x = in_image % geometry.width;
  Pixels result{0, 0};
  for (unsigned row = 0; row < 64; ++row, ++q) {
    if (q < geometry.total_extent && y > 0 && y + 1 < height && x > 0 && x + 1 < geometry.width) {
      if (row < 32) result.low |= 1U << row;
      else result.high |= 1U << (row - 32);
    }
    if (++x == geometry.width) {
      x = 0;
      if (++y == height) y = 0;
    }
  }
  return result;
}
}  // namespace unary_tile
