#pragma once

#include "unary_parameters.h"
#include "window_stream.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <vector>

// The tag-7 export packet of a production window stream (conv3x3w.stream_schedule
// exports=N): which tile shape the device controller walks and the complete
// parameter object the host uploads as the tile's last B object.
namespace window_exports {

// The padded grid the producer runs on: valid pixels are q < total with an
// interior row and column of a (height + 2) x wp image.
struct Grid { int64_t wp, height, total; };

// Tile shapes measured on hardware (docs/window_outputs.md). Sum keeps its
// two pixel halves adjacent with doubled core origins (a prologue sum's
// rtp[RTP_CORE] holds them doubled already), a narrow conv puts its
// halves a group apart, a wide tile splits channels.
// TODO: sums over more than 64 channels (plane iterations) and other stream
// modes; revisit when the planner places exports there.
inline unary_export_packet::TileShape tile_shape(const window_stream::Descriptor& d) {
  if (!d.exports) throw std::invalid_argument("window stream has no exports");
  if (d.add) {
    if (d.chunks != 1) throw std::invalid_argument("sum exports need one 64-channel plane");
    // A prologue sum's rtp[RTP_CORE] is already the doubled origin (the
    // prologue's padding rows), so it takes scale 1. Wide grids add the
    // segment shift there too.  TODO: wide prologue sums (revisit when the
    // planner places one).
    if (d.prologue && d.wp > 66) throw std::invalid_argument("wide prologue sum exports");
    return {64, 4096, 64, d.prologue ? 1u : 2u, 1};
  }
  if (d.stats || d.coef || d.epilogue || d.phase || d.pool || d.merge || d.split || d.fold || d.unfold || d.max)
    throw std::invalid_argument("window stream mode has no export tile");
  if (d.narrow) return {64, 4096, 2048, 1, 1};
  return {128, 2048, 0, 1, 1};
}

inline unsigned operation_mask(const window_stream::Descriptor& d) {
  return (d.tanh ? 1u : 0u) | (d.sigmoid ? 2u : 0u) | (d.clamp ? 4u : 0u) | (d.tanh_backward ? 8u : 0u) |
         (d.sigmoid_backward ? 16u : 0u) | (d.clamp_backward ? 32u : 0u) | (d.abs ? 64u : 0u) | (d.sgn ? 128u : 0u) |
         (d.channel_sum ? 256u : 0u) | (d.log_sigmoid ? 512u : 0u) | (d.channel_layout ? 1024u : 0u) |
         (d.log_sigmoid_backward ? 2048u : 0u);
}

// channels: the producer's valid output channels in this tile. exports: in
// region order (export j lands in C region j).
inline void write_packet(uint32_t* object, const window_stream::Descriptor& d, const Grid& grid, uint32_t channels,
                         const std::vector<unary_parameters::Export>& exports) {
  using namespace unary_export_packet;
  const auto shape = tile_shape(d);
  if (exports.size() != size_t(d.exports)) throw std::invalid_argument("packet export count differs from its stream");
  if (!channels || channels > shape.columns) throw std::invalid_argument("invalid export source channels");
  if (grid.wp < 3 || grid.height < 1 || grid.total < (grid.height + 2) * grid.wp || grid.total > INT32_MAX)
    throw std::invalid_argument("invalid export grid");
  std::memset(object, 0, object_words * sizeof(uint32_t));
  // The prologue object's header (write_prologue_object): slope bits of bf16
  // 1.0, then the half's valid channel count where a prologue has its enable.
  for (uint32_t half = 0; half < 2; ++half) {
    const uint32_t count = shape.columns == 64 ? (half ? 0 : channels)
                                               : uint32_t(std::max<int64_t>(0, std::min<int64_t>(64, int64_t(channels) - 64 * half)));
    const uint32_t header[8] = {uint32_t(grid.wp), uint32_t((grid.height + 2) * grid.wp), uint32_t(grid.total),
                                0x3f800000u, count, 0, 0, 0};
    std::memcpy(object + half * half_words + header_word, header, sizeof header);
  }
  unary_parameters::write(object, object_words, shape, operation_mask(d), exports);
}
}  // namespace window_exports
