#pragma once

#include "row_declarations.h"
#include "channel_writes.h"
#include "unary_parameters.h"
#include "window_stream.h"
#include "allocation_version.h"

namespace row_input_projection {
struct Read {
  step_graph::Read value;
  step_graph::Tensor parent;
  int64_t first, channels;
};
struct ExternalRead {
  step_graph::Read value;
  explicit ExternalRead(step_graph::Read read) : value(std::move(read)) {
    if (value.producer || value.view.pending || !value.argument.elements.empty())
      throw std::invalid_argument("external projection requires a ready flat argument read");
  }
};
using Declaration = std::variant<Read,ExternalRead>;
inline const step_graph::Read& read_value(const Declaration& declaration) {
  return std::visit([](const auto& read) -> const step_graph::Read& { return read.value; },declaration);
}
struct Boundary {
  row_declarations::Boundary source;
  allocation_version::Stamp version;
  int64_t physical_channels;
};
using Parent = std::variant<row_declarations::ChannelProjection,Boundary>;
inline row_declarations::Reference reference(const Parent& parent) {
  return std::visit([](const auto& value) { return row_declarations::Reference{value.source}; },parent);
}
inline bool same_version(const Boundary& boundary,const allocation_version::Stamp& current) {
  return boundary.version.matches(current.identity.lock(),current.epoch);
}
inline int64_t physical_channels(const Parent& parent) {
  return std::visit([](const auto& value) -> int64_t {
    if constexpr (std::is_same_v<std::decay_t<decltype(value)>,Boundary>) return value.physical_channels;
    else return int64_t(value.parent.value.blocks)*value.parent.value.rows.row_stride;
  },parent);
}
inline bool valid_read(const Read& read) {
  return read.parent.sizes.size()==4 && read.parent.sizes[1]>0 && read.first>=0 &&
      read.first<read.parent.sizes[1] && read.channels>0 && read.channels<=read.parent.sizes[1]-read.first;
}
struct SourceTile { int64_t block, first, channels, next_channels = 0; };
inline std::optional<SourceTile> source_tile(const Read& read) {
  if (!valid_read(read) || read.channels>128) return std::nullopt;
  const int64_t block = read.first / 128;
  const int64_t next = read.channels > 128 - read.first % 128
      ? std::min<int64_t>(128, read.parent.sizes[1] - (block + 1) * 128) : 0;
  return SourceTile{block, read.first % 128, std::min<int64_t>(128, read.parent.sizes[1] - block * 128), next};
}
inline std::optional<Read> project_read(const step_graph::Dataflow& flow, size_t reader, size_t argument,
                                      const step_graph::Tensor& parent) {
  if (reader >= flow.reads.size()) return std::nullopt;
  const auto* read = flow.read(reader, argument);
  if (!read || (read->producer && *read->producer >= reader) || !step_graph::contiguous(parent) ||
      parent.offset != 0 || parent.sizes.size() != 4 ||
      channel_writes::same_view(parent, read->view)) return std::nullopt;
  const auto first = channel_writes::channel_offset(read->view, parent);
  if (!first) return std::nullopt;
  Read result{*read, parent, *first, read->view.sizes[1]};
  return valid_read(result) ? std::optional<Read>{std::move(result)} : std::nullopt;
}
inline program_stream::Required<window_stream::Materialize> materialize_input(const Read& read, int64_t groups,
                                                                            const program_stream::Catalogue& catalogue) {
  const auto tile = source_tile(read);
  if (!tile) throw std::invalid_argument("projected tile needs at most 128 output channels");
  window_stream::Exports outputs;
  outputs.count = 1;
  outputs.channel_layout = true;
  return window_stream::require_program(window_stream::Materialize{groups, read.parent.sizes[3] + 2,
      (tile->channels + 63) / 64, outputs}, catalogue);
}
struct Tile {
  Read read;
  program_stream::Required<window_stream::Materialize> work;
};
// Each tile retains the complete logical read identity. Its range names only
// the part written into one output plane, not a fabricated tensor view.
inline std::vector<Tile> input_tiles(const Read& read,int64_t groups,const program_stream::Catalogue& catalogue) {
  if (!valid_read(read)) throw std::invalid_argument("invalid projected input range");
  std::vector<Tile> tiles;
  tiles.reserve(size_t((read.channels-1)/128+1));
  for (int64_t offset=0;offset<read.channels;) {
    const int64_t count=std::min<int64_t>(128,read.channels-offset);
    Read part{read.value,read.parent,read.first+offset,count};
    auto work=materialize_input(part,groups,catalogue);
    tiles.push_back({std::move(part),std::move(work)});
    offset+=count;
  }
  return tiles;
}
struct Plan {
  row_declarations::ChannelProjection source;
  std::vector<Tile> tiles;
};
// Read aligned whole parent planes. Integer placement gathers each output
// plane, including odd channel offsets, without an unaligned DMA address.
inline std::optional<Plan> project_input_rows(const row_declarations::Table& values,
    const step_graph::Dataflow& flow, const step_graph::Read& read, int64_t groups,
    const program_stream::Catalogue& catalogue) {
  auto source = row_declarations::projected_channels(values, flow, read);
  if (!source || groups <= 0 || row_declarations::same_view(source->parent.view, read.view))
    return std::nullopt;
  Read logical{read, source->parent.view, source->first, source->channels};
  auto tiles=input_tiles(logical,groups,catalogue);
  for (const auto& part:tiles) {
    const auto tile=source_tile(part.read);
    if (!tile || size_t(tile->block+bool(tile->next_channels))>=source->parent.value.blocks) return std::nullopt;
    const int64_t chunks=(tile->channels+63)/64;
    if (source->parent.value.rows.row_stride<chunks*64 ||
        tile->first+part.read.channels>chunks*64+tile->next_channels) return std::nullopt;
  }
  return Plan{std::move(*source),std::move(tiles)};
}
inline unary_parameters::Export placement(const Read& read) {
  const auto tile = source_tile(read);
  if (!tile) throw std::invalid_argument("projected tile needs at most 128 output channels");
  unary_parameters::Operation operation = tile->next_channels
      ? unary_parameters::Operation{unary_parameters::ChannelSpan{uint32_t(tile->next_channels)}}
      : unary_parameters::Operation{unary_parameters::ChannelPlace{0}};
  return {std::move(operation), uint32_t(tile->first), uint32_t(read.channels)};
}
}  // namespace row_input_projection
