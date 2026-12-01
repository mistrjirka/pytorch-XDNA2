#include "unary_math.h"
#include "unary_tile_geometry.h"
#include "unary_export_packet.h"
#if UNARY_EXPORT_MASK & 256
#include "channel_reduction.h"
#endif
#if UNARY_EXPORT_MASK & 512
#include "log_sigmoid.h"
#endif
#if UNARY_EXPORT_MASK & 1024
#include "channel_placement.h"
#endif

#if UNARY_EXPORT_MASK & 2048
#include "log_sigmoid_backward.h"
#ifdef UNARY_SAVED_INPUT_ONLY
// The current B lease spans both saved A windows and all exports. Only this
// unused local prefix changes, never packet records or the source DDR object.
extern "C" void unary_export_saved_input(const bfloat16* saved,void* parameters) {
  static_assert(unary_log_sigmoid::negative_mask_words+unary_export_packet::saved_predicates_word<=
                unary_export_packet::records_word);
  unary_log_sigmoid::preserve_input_predicates<WIN_R>(reinterpret_cast<const uint16_t*>(saved),
      static_cast<uint32_t*>(parameters)+unary_export_packet::saved_predicates_word);
}
#endif
#endif

#ifndef UNARY_SAVED_INPUT_ONLY
// Bits 0..2: tanh, sigmoid, clamp. Bits 3..5: their backwards, which read a
// saved window (the forward output for tanh / sigmoid, the input for clamp).
// Bits 6, 7: abs (the sign bit cleared, torch keeps a NaN's payload) and sgn.
static_assert(UNARY_EXPORT_MASK >= 0 && UNARY_EXPORT_MASK <= 4095);

// Invalid lanes went in as zero but leave the math as f(0). A vector select is
// smaller than a lane loop (the head image is code bound). It is a leaf of its
// own: inlined, its vector cost the caller 64 frame bytes, and core data binds.
__attribute__((noinline)) static void zero_invalid(uint16_t* lanes, unsigned keep) {
  aie::store_v(lanes, aie::select(aie::zeros<uint16_t, 16>(), aie::load_v<16>(lanes), aie::mask<16>::from_uint32(keep)));
}

#if defined(RTP_COMPACT_EXPORT) && (UNARY_EXPORT_MASK & 16)
// One part is eight pixels. Each half produces 64 rows from the same first
// channel block. Compact the low four lanes of four adjacent pixels into a
// single vector before doing any derivative work.
static void sigmoid_c4_part(const uint16_t* source, const uint16_t* saved,
                            uint16_t* target, unsigned half, unsigned row,
                            unsigned channels, unary_tile::Pixels valid) {
  auto pixels = [](const uint16_t* p) {
    // A saved half starts at WIN_R/2=99 rows on the wide-grid path.
    return aie::interleave_unzip(aie::load_unaligned_v<16>(p, 8),
                                 aie::load_unaligned_v<16>(p + 16, 8), 4).first;
  };
  const unsigned offset = unary_tile::offset(half, row, 0);
  const unsigned saved_offset = (half * (WIN_R / 2) + row) * 8;
  const unsigned lanes = (1u << channels) - 1;
  for (unsigned j = 0; j < 8; j += 4) {
    alignas(32) uint16_t g[16], y[16];
    aie::store_v(g, pixels(source + offset + j * 8));
    aie::store_v(y, pixels(saved + saved_offset + j * 8));
    auto* out = target + j * 4;
    unary_math::backward<2>(unary_math::Backward::Sigmoid, g, y, out);
    unsigned keep = 0;
    for (unsigned i = 0; i < 4; ++i)
      if (valid.contains(row + j + i)) keep |= lanes << (4 * i);
    zero_invalid(out, keep);
  }
}
#endif

// Keep the producer tile immutable. Independent exports share one 512-value
// row-major DMA slot, not a full-tile backup or a restore between operations.
// saved: the tile's saved window (window layout: channel blocks of 8, half h
// from row h * WIN_R / 2), or an unread placeholder without backward exports.
extern "C" void unary_export_part(const bfloat16* tile, const bfloat16* saved, const void* parameters,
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
  const auto* stored = reinterpret_cast<const uint16_t*>(saved);
  auto* target = reinterpret_cast<uint16_t*>(part);
#if defined(RTP_COMPACT_EXPORT) && (UNARY_EXPORT_MASK & 16)
  if (rtp[RTP_COMPACT_EXPORT]) {
    // Host lowering admits only narrow sigmoid, first channel 0, C <= 4.
    sigmoid_c4_part(source, stored, target, half, first_row, spec.channels, valid);
    aie::set_rounding(rounding);
    return;
  }
#endif
#if UNARY_EXPORT_MASK & 1024
  if (spec.mode == packet::Mode::ChannelReplace || spec.mode == packet::Mode::ChannelKeep) {
    channel_placement::replace_part(source, stored, target, {spec.first, spec.lower, spec.channels},
                                    spec.upper, WIN_R, unsigned(ordinal), valid);
    aie::set_rounding(rounding);
    return;
  }
  if (spec.mode == packet::Mode::ChannelSpan) {
    channel_placement::copy_span_part(source, stored, target, spec.first, spec.channels, WIN_R,
                                      unsigned(ordinal), valid);
    aie::set_rounding(rounding);
    return;
  }
  if (spec.mode == packet::Mode::ChannelPlace) {
    channel_placement::copy_part(source, target, {spec.first, spec.lower, spec.channels}, shape.columns,
                                 unsigned(ordinal), valid);
    aie::set_rounding(rounding);
    return;
  }
  if (spec.mode == packet::Mode::ConstantFill) {
    channel_placement::fill_part(target, uint16_t(spec.lower), spec.channels, shape.columns,
                                 unsigned(ordinal), valid);
    aie::set_rounding(rounding);
    return;
  }
  if (spec.mode == packet::Mode::ChannelZero) {
    #pragma clang loop unroll(disable)
    for (unsigned index = 0; index < 512; index += 16)
      aie::store_v(target + index, aie::zeros<uint16_t, 16>());
    aie::set_rounding(rounding);
    return;
  }
#endif
  bool backward = spec.mode == packet::Mode::TanhBackward || spec.mode == packet::Mode::SigmoidBackward ||
                  spec.mode == packet::Mode::ClampBackward;
#if UNARY_EXPORT_MASK & 2048
  backward = backward || spec.mode == packet::Mode::LogSigmoidBackward;
  alignas(64) uint16_t negative[16];
#endif
  alignas(64) uint16_t kept[16];
#if UNARY_EXPORT_MASK & 256
  if (spec.mode == packet::Mode::ChannelSum) {
    #pragma clang loop unroll(disable)
    for (unsigned index = 0; index < 512; index += 16)
      aie::store_v(target + index, aie::zeros<uint16_t, 16>());
    if (narrow || half == 0) {
      channel_reduction::sum_pixels(source, kept, narrow, half, first_row, spec.first, spec.channels, valid);
      for (unsigned row = 0; row < 8; ++row) target[row * 64] = kept[row];
    }
    aie::set_rounding(rounding);
    return;
  }
#endif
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
      if constexpr (UNARY_EXPORT_MASK & (56|2048)) {
        const unsigned block = narrow ? half : input / 64, c = input % 64;
        kept[lane] = real && backward ? stored[(c / 8) * WIN_R * 8 + (block * (WIN_R / 2) + row) * 8 + c % 8] : 0;
#if UNARY_EXPORT_MASK & 2048
        negative[lane] = real && spec.mode == packet::Mode::LogSigmoidBackward ?
            unary_log_sigmoid::input_predicate(object+packet::saved_predicates_word,block,row,c) : 0;
#endif
      }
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
    if constexpr (UNARY_EXPORT_MASK & 24)
      if (spec.mode == packet::Mode::TanhBackward || spec.mode == packet::Mode::SigmoidBackward)
        unary_math::backward<(UNARY_EXPORT_MASK >> 3) & 3>(spec.mode == packet::Mode::TanhBackward ?
            unary_math::Backward::Tanh : unary_math::Backward::Sigmoid, target + index, kept, target + index);
    if constexpr (UNARY_EXPORT_MASK & 32)
      if (spec.mode == packet::Mode::ClampBackward)
        #pragma clang loop unroll(disable)
        for (unsigned lane = 0; lane < 16; ++lane)
          target[index + lane] = unary_bits::interval_gradient(target[index + lane], kept[lane], spec.lower, spec.upper,
                                                               int(spec.present >> 2) & 3, int(spec.present) & 3);
    if constexpr (UNARY_EXPORT_MASK & 64)
      if (spec.mode == packet::Mode::Abs)
        #pragma clang loop unroll(disable)
        for (unsigned lane = 0; lane < 16; ++lane) target[index + lane] &= 0x7fffU;
    if constexpr (UNARY_EXPORT_MASK & 128)
      if (spec.mode == packet::Mode::Sgn)
        #pragma clang loop unroll(disable)
        for (unsigned lane = 0; lane < 16; ++lane) target[index + lane] = unary_bits::sign(target[index + lane]);
#if UNARY_EXPORT_MASK & 512
    if (spec.mode == packet::Mode::LogSigmoid || spec.mode == packet::Mode::LogSigmoidBuffer)
      unary_log_sigmoid::forward(target + index, target + index,
          spec.mode == packet::Mode::LogSigmoidBuffer ? unary_log_sigmoid::Output::Buffer : unary_log_sigmoid::Output::Value);
#endif
#if UNARY_EXPORT_MASK & 2048
    if (spec.mode == packet::Mode::LogSigmoidBackward)
      unary_log_sigmoid::backward(target+index,negative,kept,target+index);
#endif
    zero_invalid(target + index, keep);
  }
  aie::set_rounding(rounding);
}
#endif
