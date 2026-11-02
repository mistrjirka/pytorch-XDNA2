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
struct EpilogueLayout {
  int64_t mask_stride, dot_stride;
  bool matches(int64_t mask, int64_t dot) const { return mask_stride == mask && dot_stride == dot; }
};
// These are conditional format declarations. Materialization can change the
// actual mask layout, so execution must validate before consuming the stream.
inline std::optional<EpilogueLayout> epilogue_layout(const Declaration& mask, const Declaration* dot,
                                                    window_inputs::RowRead read) {
  const auto mask_rows = merge_source(mask, read);
  if (!mask_rows) return std::nullopt;
  if (!dot) return EpilogueLayout{mask_rows->row_stride, 0};
  const auto dot_rows = merge_source(*dot, read);
  if (!dot_rows) return std::nullopt;
  const auto& a = mask.value.rows;
  const auto& b = dot->value.rows;
  const bool same = mask.value.producer == dot->value.producer &&
      std::tie(a.base, a.margin, a.row_stride, a.block_stride) == std::tie(b.base, b.margin, b.row_stride, b.block_stride);
  return EpilogueLayout{mask_rows->row_stride, same ? 0 : dot_rows->row_stride};
}
}  // namespace row_declarations
