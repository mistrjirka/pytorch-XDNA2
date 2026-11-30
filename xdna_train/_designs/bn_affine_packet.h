#pragma once

#include <stdint.h>

// Folded BN coefficient record shared by coef_chunk and row consumers.
namespace bn_affine_packet {
inline constexpr int half_channels = 64;
inline constexpr int half_bytes = 4096;
inline constexpr int shift_bytes = 1024;
inline constexpr int group_channels = 8;
inline constexpr int tile_words = 64;
// Backward coefficient tag 2 publishes five channel vectors in the second
// sum-B object, instead of a compressed affine for each operand.
inline constexpr int stable_backward = 2;
inline constexpr int dx_fields = 5;
inline constexpr int dx_geometry_byte = 3072;
inline constexpr int coefficient_word(int channel, int row = 0) {
  return (channel / group_channels) * tile_words + row * group_channels + channel % group_channels;
}
}
