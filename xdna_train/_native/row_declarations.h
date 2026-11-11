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
// A mutation can publish a whole-storage value without returning that view.
// Its identity must not masquerade as one of the operation's tensor outputs.
struct Written {
  size_t node;
  int64_t sid;
  bool operator<(const Written& other) const { return std::tie(node, sid) < std::tie(other.node, other.sid); }
};
using Reference = std::variant<Output, Written>;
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
  using Entry = std::variant<Declaration, Ambiguous>;
  std::map<Reference, Entry> values;
  void insert(Reference reference, Declaration value) {
    const auto [entry, inserted] = values.emplace(std::move(reference), std::move(value));
    if (!inserted) entry->second = Ambiguous{};
  }
public:
  void declare(Output output, Declaration value) { insert(output, std::move(value)); }
  // The handler supplies a whole-value recipe. A partial graph write proves
  // only mutation identity, not allocation extent or physical row readiness.
  void declare_written(const step_graph::Dataflow& flow, size_t node, Declaration value) {
    const auto& view = value.view;
    if (node >= flow.writes.size() || value.value.producer != node || view.sid < 0 || !view.xdna ||
        view.dtype != "BFloat16" || view.sizes.size() != 4 || view.offset != 0 || !step_graph::contiguous(view) ||
        std::any_of(view.sizes.begin(), view.sizes.end(), [](int64_t size) { return size <= 0; }))
      throw std::invalid_argument("invalid whole written-row declaration");
    bool mutation = false;
    for (const auto& write : flow.writes[node]) {
      if (write.view.sid != view.sid) continue;
      if (std::holds_alternative<step_graph::Output>(write.origin))
        throw std::invalid_argument("written rows cannot replace a fresh output role");
      mutation = true;
    }
    if (!mutation) throw std::invalid_argument("written rows have no matching mutation");
    const Written reference{node, view.sid};
    insert(reference, std::move(value));
  }
  const Entry* entry(Reference reference) const {
    const auto found = values.find(reference);
    return found == values.end() ? nullptr : &found->second;
  }
  const Declaration* read(Output output, const step_graph::Tensor& view) const {
    const auto* found = entry(output);
    const auto* value = found ? std::get_if<Declaration>(found) : nullptr;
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
struct WriterRows {
  Reference source;
  const Declaration* declaration;
};
inline std::optional<WriterRows> writer_rows(const Table& table, const step_graph::Dataflow& flow,
                                             const step_graph::Read& read) {
  if (!read.producer || *read.producer >= flow.writes.size()) return std::nullopt;
  const Written written{*read.producer, read.view.sid};
  if (const auto* entry = table.entry(written)) {
    const auto* declaration = std::get_if<Declaration>(entry);
    if (!declaration) return std::nullopt;  // conflicting declarations never fall back to an output
    return WriterRows{written, declaration};
  }
  const auto* write = flow.output_write(read);
  const auto output = flow.output(read);
  if (!write || !output) return std::nullopt;
  const Output reference{*read.producer, *output};
  const auto* declaration = table.read(reference, write->view);
  if (!declaration) return std::nullopt;
  return WriterRows{reference, declaration};
}
// Existing primary-output consumers keep their explicit output-role contract.
// Written snapshots require an explicit read, not an inferred output-zero key.
inline const Declaration* written_rows(const Table& table, const step_graph::Dataflow& flow,
                                       const step_graph::Read& read) {
  const auto value = writer_rows(table, flow, read);
  return value && std::holds_alternative<Written>(value->source) && same_view(value->declaration->view, read.view)
      ? value->declaration : nullptr;
}
struct ChannelProjection {
  Reference source;
  Declaration parent;
  step_graph::Read read;
  int64_t first, channels;
};

// A scoped projection never relaxes Table::read's whole-view identity. First
// resolve an explicit whole writer value, then describe its exact channel slice.
// An alias return does not infer its parent. This is not physical availability
// or fragment admission.
inline std::optional<ChannelProjection> projected_channels(const Table& table, const step_graph::Dataflow& flow,
                                                           const step_graph::Read& read) {
  const auto writer = writer_rows(table, flow, read);
  if (!writer) return std::nullopt;
  const auto* parent = writer->declaration;
  if (!std::holds_alternative<forward_row_values::Identity>(parent->value.transform)) return std::nullopt;
  const auto& a = parent->view;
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
  return ChannelProjection{writer->source, *parent, read, first, channels};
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
