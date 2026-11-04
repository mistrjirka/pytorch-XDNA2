#pragma once

#include "forward_row_values.h"
#include "step_graph.h"
#include <map>
#include <tuple>

namespace row_declarations {
struct Output {
  size_t node, index;
  bool operator<(const Output& other) const { return std::tie(node, index) < std::tie(other.node, other.index); }
};
struct Declaration {
  step_graph::Tensor view;
  // Producer and coefficient IDs are graph-global here, not local buffer slots.
  forward_row_values::Value value;
};
struct Ambiguous {};
inline bool same_view(const step_graph::Tensor& a, const step_graph::Tensor& b) {
  return a.sizes == b.sizes && a.strides == b.strides && a.offset == b.offset && a.dtype == b.dtype && a.xdna == b.xdna;
}
class Table {
  std::map<Output, std::variant<Declaration, Ambiguous>> values;
public:
  void declare(Output output, Declaration value) {
    const auto [entry, inserted] = values.emplace(output, std::move(value));
    if (!inserted) entry->second = Ambiguous{};
  }
  const Declaration* read(Output output, const step_graph::Tensor& view) const {
    const auto entry = values.find(output);
    if (entry == values.end()) return nullptr;
    const auto* value = std::get_if<Declaration>(&entry->second);
    return value && same_view(value->view, view) ? value : nullptr;
  }
};

inline std::optional<forward_row_values::Value> globalize(forward_row_values::Value value,
                                                         const std::vector<size_t>& nodes) {
  if (value.producer >= nodes.size()) return std::nullopt;
  value.producer = nodes[value.producer];
  if (auto* coefficients = std::get_if<forward_row_values::Coefficients>(&value.transform)) {
    if (coefficients->stage >= nodes.size()) return std::nullopt;
    coefficients->stage = nodes[coefficients->stage];
  } else if (auto* activated = std::get_if<forward_row_values::ActivatedCoefficients>(&value.transform)) {
    if (activated->stage >= nodes.size()) return std::nullopt;
    activated->stage = nodes[activated->stage];
  }
  return value;
}
struct MergeSource { int64_t row_stride, output_width; size_t blocks; };
inline std::optional<MergeSource> merge_source(const Declaration& value, window_inputs::RowRead read) {
  const int64_t stride = value.value.rows.row_stride;
  if ((stride != 64 && stride != 128) || read.channels <= 0 || read.channels % 64 || read.block != 0) return std::nullopt;
  if (read.channels > stride && read.channels % 128) return std::nullopt;
  const size_t blocks = read.channels <= stride ? 1 : size_t(read.channels / 128);
  if (blocks > value.value.blocks) return std::nullopt;
  read.block = 0;
  if (!window_inputs::read_offset(value.value.rows, read)) return std::nullopt;
  // Block offsets are affine and nonnegative. Checking both ends covers all.
  read.block = int64_t(blocks - 1);
  if (!window_inputs::read_offset(value.value.rows, read)) return std::nullopt;
  return MergeSource{stride, blocks > 1 ? read.channels : stride, blocks};
}
inline const Declaration* primary_rows(const Table& table, const step_graph::Dataflow& flow, const step_graph::Read& read) {
  const auto output = flow.output(read);
  return read.producer && output == std::optional<size_t>(0) ? table.read({*read.producer, *output}, read.view) : nullptr;
}
struct ChannelProjection {
  Output source;
  Declaration parent;
  step_graph::Read read;
  int64_t first, channels;
};

// A scoped projection never relaxes Table::read's whole-view identity. First
// match the writer's complete output, then describe its exact channel slice.
// This declares a future read, not physical availability or fragment admission.
inline std::optional<ChannelProjection> projected_channels(const Table& table, const step_graph::Dataflow& flow,
                                                           const step_graph::Read& read) {
  const auto* write = flow.output_write(read);
  const auto output = flow.output(read);
  if (!write || !output || !read.producer) return std::nullopt;
  const auto* parent = table.read({*read.producer, *output}, write->view);
  if (!parent || !std::holds_alternative<forward_row_values::Identity>(parent->value.transform)) return std::nullopt;
  const auto& a = write->view;
  const auto& b = read.view;
  if (!a.xdna || !b.xdna || a.dtype != "BFloat16" || b.dtype != a.dtype || a.sizes.size() != 4 ||
      b.sizes.size() != 4 || !step_graph::contiguous(a) || b.strides.size() != 4 ||
      a.offset < 0 || b.offset < a.offset) return std::nullopt;
  for (size_t d = 0; d < 4; ++d) {
    if (a.sizes[d] <= 0 || b.sizes[d] <= 0 || b.strides[d] < 0 ||
        (d != 1 && a.sizes[d] != b.sizes[d]) ||
        (b.sizes[d] > 1 && a.strides[d] != b.strides[d])) return std::nullopt;
  }
  if (a.sizes[2] > std::numeric_limits<int64_t>::max() / a.sizes[3]) return std::nullopt;
  const int64_t pixels = a.sizes[2] * a.sizes[3], offset = b.offset - a.offset;
  if (offset % pixels) return std::nullopt;
  const int64_t first = offset / pixels, channels = b.sizes[1];
  if (first >= a.sizes[1] || channels > a.sizes[1] - first) return std::nullopt;
  const auto& rows = parent->value.rows;
  const int64_t limit = std::numeric_limits<int64_t>::max();
  if (a.sizes[2] > limit - 2 || a.sizes[3] > limit - 2) return std::nullopt;
  const int64_t wp = a.sizes[3] + 2, hp = a.sizes[2] + 2;
  if (a.sizes[0] > limit / hp || a.sizes[0] * hp > limit / wp ||
      rows.wp != wp || rows.rows != a.sizes[0] * hp * wp) return std::nullopt;
  const size_t blocks = parent->value.blocks;
  if ((rows.row_stride != 64 && rows.row_stride != 128) || !blocks ||
      blocks > size_t(std::numeric_limits<int64_t>::max() / rows.row_stride) ||
      size_t((a.sizes[1] - 1) / rows.row_stride + 1) != blocks ||
      (rows.row_stride == 64 && blocks != 1)) return std::nullopt;
  const int64_t physical_channels = int64_t(blocks) * rows.row_stride;
  if (!merge_source(*parent, {rows.wp, rows.rows, physical_channels, rows.rows, 0})) return std::nullopt;
  return ChannelProjection{{*read.producer, *output}, *parent, read, first, channels};
}

// These are conditional format declarations. Materialization can change the
// actual mask layout, so execution must validate before consuming the stream.
inline std::optional<window_inputs::EpilogueLayout> epilogue_layout(const Declaration& mask, const Declaration* dot,
                                                    window_inputs::RowRead read) {
  const auto mask_rows = merge_source(mask, read);
  if (!mask_rows) return std::nullopt;
  if (!dot) return window_inputs::EpilogueLayout{mask_rows->row_stride, 0};
  const auto dot_rows = merge_source(*dot, read);
  if (!dot_rows) return std::nullopt;
  const auto& a = mask.value.rows;
  const auto& b = dot->value.rows;
  const bool same = mask.value.producer == dot->value.producer &&
      std::tie(a.base, a.margin, a.row_stride, a.block_stride) == std::tie(b.base, b.margin, b.row_stride, b.block_stride);
  return window_inputs::EpilogueLayout{mask_rows->row_stride, same ? 0 : dot_rows->row_stride};
}
}  // namespace row_declarations
