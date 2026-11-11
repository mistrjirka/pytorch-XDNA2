#pragma once

#include <cstddef>
#include <cstdint>

// Shared host/device wire format. Legacy parameter writers keep header tag 0.
namespace unary_export_packet {
inline constexpr size_t object_words = 2304;
inline constexpr size_t half_words = 1024;
inline constexpr size_t header_word = 768;
inline constexpr size_t records_word = 256;
inline constexpr size_t record_words = 6;
inline constexpr size_t max_records = (header_word - records_word) / record_words;
inline constexpr uint32_t tag = 7;
// Header word: 1 when the stage sends one saved window per tile (Xe), which
// the backward modes read. The controller acquires it after the packet.
inline constexpr size_t saved_word = header_word + 14;

// The backward modes read the saved value at the tile's position: tanh and
// sigmoid their forward output, clamp its forward input.
// Abs and Sgn are exact bit functions (an L1 loss and its backward).
enum class Mode : uint32_t { Copy = 0, Tanh = 1, Sigmoid = 2, Clamp = 3, TanhBackward = 4, SigmoidBackward = 5,
                             ClampBackward = 6, Abs = 7, Sgn = 8, ChannelSum = 9, LogSigmoid = 10, LogSigmoidBuffer = 11,
                             ChannelPlace = 12, ChannelZero = 13 };
struct Record {
  Mode mode;
  uint32_t first, channels, lower, upper, present;
};
// Sum has adjacent pixel halves and scaled core origins. Convolution may
// instead split channels or distant pixel groups. Do not infer one from its RTPs.
struct TileShape {
  uint32_t columns, group_rows, half_rows, core_scale, tiles_per_group;
};
inline TileShape shape(const uint32_t* object) {
  const auto* words = object + header_word + 9;
  return {words[0], words[1], words[2], words[3], words[4]};
}

// The host validates bounds and the program's requested operation mask before
// upload. Reading individual words avoids aliasing a uint32_t array as a struct.
inline Record read(const uint32_t* object, size_t index) {
  const auto* words = object + records_word + index * record_words;
  return {static_cast<Mode>(words[0]), words[1], words[2], words[3], words[4], words[5]};
}
}  // namespace unary_export_packet
