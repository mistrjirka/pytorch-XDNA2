#include "unary_math.h"
#include "unary_tile_geometry.h"
#include "unary_export_packet.h"

static_assert(UNARY_EXPORT_MASK >= 0 && UNARY_EXPORT_MASK <= 7);

// Keep the producer tile immutable. Independent exports share one 512-value
// row-major DMA slot, not a full-tile backup or a restore between operations.
extern "C" void unary_export_part(const bfloat16* tile, const void* parameters,
                                  bfloat16* part, const int32_t* rtp,
                                  int32_t tile_index, int32_t output, int32_t ordinal) {
  namespace packet = unary_export_packet;
  const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto* object = static_cast<const uint32_t*>(parameters);
  const auto* header = object + packet::header_word;
  const auto spec = packet::read(object, unsigned(output));
  const auto shape = packet::shape(object);
  const bool narrow = shape.columns == 64;
  const unsigned half = unsigned(ordinal) / 8;
  const unsigned first_row = (unsigned(ordinal) % 8) * 8;
  const unsigned channels = narrow ? header[4] : header[4] + object[packet::half_words + packet::header_word + 4];
  const auto valid = unary_tile::pixels({header[0], header[1], header[2], header[5] + half * shape.half_rows},
      uint32_t(tile_index) / shape.tiles_per_group, uint32_t(rtp[RTP_CORE]) * shape.core_scale, shape.group_rows);
  const auto* source = reinterpret_cast<const uint16_t*>(tile);
  auto* target = reinterpret_cast<uint16_t*>(part);
  #pragma clang loop unroll(disable)
  for (unsigned index = 0; index < 512; index += 16) {
    unsigned keep = 0;
    #pragma clang loop unroll(disable)
    for (unsigned lane = 0; lane < 16; ++lane) {
      const unsigned at = index + lane;
      const unsigned row = first_row + at / 64;
      const unsigned column = (narrow ? 0 : half * 64) + at % 64;
      const unsigned input = spec.first + column;
      const bool real = valid.contains(row) && column < spec.channels && input < channels;
      target[at] = real ? source[unary_tile::offset(narrow ? half : input / 64, row, input % 64)] : 0;
      if (real) keep |= 1U << lane;
    }
    if constexpr (UNARY_EXPORT_MASK & 3)
      if (spec.mode == packet::Mode::Tanh || spec.mode == packet::Mode::Sigmoid)
        unary_math::forward<UNARY_EXPORT_MASK & 3>(spec.mode == packet::Mode::Tanh ?
            unary_math::Forward::Tanh : unary_math::Forward::Sigmoid, target + index, target + index);
    if constexpr (UNARY_EXPORT_MASK & 4)
      if (spec.mode == packet::Mode::Clamp)
        #pragma clang loop unroll(disable)
        for (unsigned lane = 0; lane < 16; ++lane)
          target[index + lane] = unary_bits::clamp(target[index + lane],
              spec.present & 1 ? spec.lower : 0xff800000U, spec.present & 2 ? spec.upper : 0x7f800000U);
    #pragma clang loop unroll(disable)
    for (unsigned lane = 0; lane < 16; ++lane)
      if (!(keep & (1U << lane))) target[index + lane] = 0;
  }
  aie::set_rounding(rounding);
}
