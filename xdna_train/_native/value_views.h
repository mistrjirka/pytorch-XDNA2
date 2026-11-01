#pragma once

#include "step_graph.h"
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <unordered_set>

namespace value_views {
struct Concat { size_t input, dimension; };
struct Nearest2x { size_t input, size; std::array<size_t, 2> scales; };
using Rule = std::variant<Concat, Nearest2x>;
using Catalogue = std::map<std::string, Rule>;
struct Read { size_t node; step_graph::Argument argument; };
struct StageValue { Read read; size_t producer; step_graph::Tensor view; };
struct BoundaryValue { Read read; std::optional<size_t> producer; };
using Source = std::variant<StageValue, BoundaryValue>;
struct Part { Source source; int64_t channels, up; };
struct Parts {
  std::vector<Part> inputs;
  std::optional<size_t> producer;
  bool fixed() const {
    for (const auto& input : inputs)
      if (std::holds_alternative<BoundaryValue>(input.source)) return false;
    return true;
  }
};
struct Geometry { int64_t channels, up; };
using GeometryParts = std::vector<Geometry>;

template <class Boundary>
std::optional<GeometryParts> resolve_parts(const Parts& parts, Boundary&& boundary) {
  GeometryParts result;
  if (parts.inputs.empty()) return std::nullopt;
  for (const auto& part : parts.inputs) {
    if (part.channels <= 0 || part.up <= 0) return std::nullopt;
    if (std::holds_alternative<StageValue>(part.source)) {
      result.push_back({part.channels, part.up});
      continue;
    }
    const auto& source = std::get<BoundaryValue>(part.source);
    if (source.producer) return std::nullopt;  // Never inspect a future opaque producer.
    auto segments = boundary(source.read, part.channels);
    if (!segments || segments->empty() || segments->size() > uint64_t(part.channels)) return std::nullopt;
    int64_t channels = 0;
    for (const auto& segment : *segments) {
      if (segment.channels <= 0 || segment.channels > part.channels - channels || segment.up <= 0 ||
          part.up > std::numeric_limits<int64_t>::max() / segment.up) return std::nullopt;
      channels += segment.channels;
      result.push_back({segment.channels, part.up * segment.up});
    }
    if (channels != part.channels) return std::nullopt;
  }
  return result;
}

struct Direct {};
struct Unsupported { std::string why; };
struct Projection { Read read; std::variant<Direct, Parts, Unsupported> value; };

inline const Read& source_read(const Source& source) {
  if (const auto* stage = std::get_if<StageValue>(&source)) return stage->read;
  return std::get<BoundaryValue>(source).read;
}
inline bool layout_ok(const step_graph::Tensor& tensor) {
  if (!tensor.xdna || tensor.dtype != "BFloat16" || tensor.sizes.size() != 4 || !step_graph::contiguous(tensor)) return false;
  for (int64_t size : tensor.sizes)
    if (size <= 0) return false;
  return true;
}
inline bool same_view(const step_graph::Tensor& a, const step_graph::Tensor& b) {
  return a.sid == b.sid && a.sizes == b.sizes && a.strides == b.strides && a.offset == b.offset && a.dtype == b.dtype;
}

inline Projection project(const step_graph::Graph& graph, const step_graph::Dataflow& flow, Read root,
                          const Catalogue& catalogue, const std::unordered_set<size_t>& single_values) {
  const auto* initial = flow.read(root.node, root.argument.index, root.argument.elements);
  if (!initial) return {root, Unsupported{"value read is absent"}};
  if (!initial->producer || single_values.count(*initial->producer) ||
      !catalogue.count(graph.at(*initial->producer).op)) return {root, Direct{}};
  struct Expansion { std::vector<Part> inputs; bool composite = false; };
  using Result = std::variant<Expansion, Unsupported>;
  std::function<Result(const Read&)> expand = [&](const Read& ref) -> Result {
    const auto* read = flow.read(ref.node, ref.argument.index, ref.argument.elements);
    if (!read || !layout_ok(read->view)) return Unsupported{"value is not contiguous 4-D bf16"};
    bool primary = false;
    if (read->producer) {
      size_t candidates = 0;
      for (const auto& write : flow.writes.at(*read->producer)) {
        if (write.view.sid != read->view.sid) continue;
        std::optional<size_t> output;
        if (const auto* fresh = std::get_if<step_graph::Output>(&write.origin)) output = fresh->index;
        else if (const auto* alias = std::get_if<step_graph::AliasedOutput>(&write.origin)) output = alias->index;
        if (!output) continue;
        ++candidates;
        primary = *output == 0;
      }
      primary = primary && candidates == 1;
    }
    const bool single = read->producer && single_values.count(*read->producer) && primary;
    auto leaf = [&]() -> Result {
      Source source = single ? Source{StageValue{ref, *read->producer, read->view}} : Source{BoundaryValue{ref, read->producer}};
      return Expansion{{Part{source, read->view.sizes[1], 1}}, false};
    };
    if (single || !read->producer) return leaf();
    const size_t writer = *read->producer;
    const auto& node = graph.at(writer);
    const auto rule = catalogue.find(node.op);
    if (rule == catalogue.end()) return leaf();
    if (node.out.empty() || !node.out[0] || !same_view(read->view, *node.out[0]))
      return Unsupported{"view of a composite output needs projection"};
    if (const auto* concat = std::get_if<Concat>(&rule->second)) {
      if (concat->input >= node.args.size() || concat->dimension >= node.args.size())
        return Unsupported{"concat arguments are absent"};
      const auto& values = node.args[concat->input];
      const auto& dimension = node.args[concat->dimension];
      if (values.kind != step_graph::Value::List || values.list.size() < 2 || dimension.kind != step_graph::Value::Scalar ||
          !std::isfinite(dimension.num) || dimension.num < -4 || dimension.num >= 4 || std::floor(dimension.num) != dimension.num)
        return Unsupported{"concat needs a tensor list and dimension"};
      const int dim = int(dimension.num) < 0 ? int(dimension.num) + 4 : int(dimension.num);
      if (dim != 1) return Unsupported{"concat is not along channels"};
      Expansion result;
      result.composite = true;
      int64_t channels = 0;
      for (size_t i = 0; i < values.list.size(); ++i) {
        const auto& value = values.list[i];
        if (value.kind != step_graph::Value::Tensor_ || !layout_ok(value.t) ||
            value.t.sizes[0] != read->view.sizes[0] || value.t.sizes[2] != read->view.sizes[2] ||
            value.t.sizes[3] != read->view.sizes[3] || value.t.sizes[1] > read->view.sizes[1] - channels)
          return Unsupported{"concat input shapes do not match"};
        channels += value.t.sizes[1];
        auto child = expand({writer, {concat->input, {i}}});
        if (const auto* failure = std::get_if<Unsupported>(&child)) return *failure;
        const auto& parts = std::get<Expansion>(child).inputs;
        result.inputs.insert(result.inputs.end(), parts.begin(), parts.end());
      }
      if (channels != read->view.sizes[1]) return Unsupported{"concat output channels do not match"};
      return result;
    }
    const auto& up = std::get<Nearest2x>(rule->second);
    if (up.input >= node.args.size() || up.size >= node.args.size() ||
        up.scales[0] >= node.args.size() || up.scales[1] >= node.args.size())
      return Unsupported{"upsample arguments are absent"};
    const auto& input = node.args[up.input];
    const auto& size = node.args[up.size];
    if (input.kind != step_graph::Value::Tensor_ || !layout_ok(input.t) || size.kind != step_graph::Value::Ints ||
        size.ints.size() != 2 || input.t.sizes[2] > std::numeric_limits<int64_t>::max() / 2 ||
        input.t.sizes[3] > std::numeric_limits<int64_t>::max() / 2 ||
        size.ints[0] != 2 * input.t.sizes[2] || size.ints[1] != 2 * input.t.sizes[3] ||
        read->view.sizes != std::vector<int64_t>{input.t.sizes[0], input.t.sizes[1], size.ints[0], size.ints[1]})
      return Unsupported{"upsample is not exact nearest 2x"};
    for (size_t argument : up.scales) {
      const auto& scale = node.args[argument];
      if (scale.kind != step_graph::Value::None && (scale.kind != step_graph::Value::Scalar || scale.num != 2.0))
        return Unsupported{"upsample scale is not exact 2x"};
    }
    auto child = expand({writer, {up.input, {}}});
    if (const auto* failure = std::get_if<Unsupported>(&child)) return *failure;
    auto result = std::get<Expansion>(std::move(child));
    result.composite = true;
    for (auto& part : result.inputs) {
      if (part.up > std::numeric_limits<int64_t>::max() / 2) return Unsupported{"upsample factor overflows"};
      part.up *= 2;
    }
    return result;
  };
  auto result = expand(root);
  if (const auto* failure = std::get_if<Unsupported>(&result)) return {root, *failure};
  auto expansion = std::get<Expansion>(std::move(result));
  if (!expansion.composite) return {root, Direct{}};
  return {root, Parts{std::move(expansion.inputs), initial->producer}};
}
}  // namespace value_views
