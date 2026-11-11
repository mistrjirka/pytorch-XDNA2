#pragma once

#include "step_graph.h"
#include <map>

namespace channel_writes {
// Catalogue semantics supply these actions. An unknown writer is not zero.
struct Unknown {};
struct Zero { step_graph::Argument target; };
struct Copy { step_graph::Argument source, target; };
using Operation = std::variant<Unknown, Zero, Copy>;

struct Assignment {
  size_t node;
  step_graph::Read source;
  step_graph::Tensor target;
  int64_t first, channels;
};
struct Observer { size_t node; step_graph::Read read; };
struct Value {
  step_graph::Tensor view;
  size_t zero;
  // These are assignments, not summands. Later writes replace earlier lanes.
  // This recipe grants no permission to remove the original mutation events.
  std::vector<Assignment> assignments;
  std::vector<Observer> observers;
};
struct Unsupported { std::string reason; };
using Description = std::variant<Value, Unsupported>;

inline bool same_argument(const step_graph::Argument& a, const step_graph::Argument& b) {
  return a.index == b.index && a.elements == b.elements;
}
inline bool same_view(const step_graph::Tensor& a, const step_graph::Tensor& b) {
  return a.sid == b.sid && a.sizes == b.sizes && a.strides == b.strides && a.offset == b.offset &&
         a.dtype == b.dtype && a.xdna == b.xdna;
}
inline bool dense_planes(const step_graph::Tensor& tensor) {
  if (!tensor.xdna || tensor.dtype != "BFloat16" || tensor.sid < 0 || tensor.offset < 0 ||
      tensor.sizes.size() != 4 || tensor.strides.size() != 4) return false;
  int64_t product = 1;
  for (size_t dimension = 4; dimension-- > 0;) {
    const int64_t count = tensor.sizes[dimension];
    if (count <= 0 || product > std::numeric_limits<int64_t>::max() / count) return false;
    if (dimension && tensor.strides[dimension] != product) return false;
    product *= count;
  }
  const int64_t sample = product / tensor.sizes[0];
  if (tensor.strides[0] < sample) return false;
  const int64_t batches = tensor.sizes[0] - 1;
  return tensor.offset <= std::numeric_limits<int64_t>::max() - sample &&
      (!batches || tensor.strides[0] <= (std::numeric_limits<int64_t>::max() - tensor.offset - sample) / batches);
}
inline std::optional<int64_t> channel_offset(const step_graph::Tensor& part, const step_graph::Tensor& full) {
  if (!dense_planes(full) || !dense_planes(part) || part.sid != full.sid || part.dtype != full.dtype || part.xdna != full.xdna ||
      part.sizes[0] != full.sizes[0] || part.sizes[2] != full.sizes[2] || part.sizes[3] != full.sizes[3] ||
      part.strides != full.strides || part.offset < full.offset) return std::nullopt;
  const int64_t plane = full.strides[1], offset = part.offset - full.offset;
  if (offset % plane) return std::nullopt;
  const int64_t first = offset / plane;
  if (first > full.sizes[1] || part.sizes[1] > full.sizes[1] - first) return std::nullopt;
  return first;
}
inline bool writes_only(const step_graph::Dataflow& flow, size_t node, const step_graph::Argument& target,
                        const step_graph::Tensor& view) {
  const auto& writes = flow.writes.at(node);
  if (writes.empty()) return false;
  for (const auto& write : writes) {
    const auto* argument = std::get_if<step_graph::Argument>(&write.origin);
    if (const auto* alias = std::get_if<step_graph::AliasedOutput>(&write.origin)) argument = &alias->argument;
    if (!argument || !same_argument(*argument, target) || !same_view(write.view, view)) return false;
  }
  return true;
}

inline std::variant<Assignment, Unsupported> assignment(const step_graph::Dataflow& flow, size_t writer,
                                                       const Copy& copy, const step_graph::Tensor& full) {
  if (writer >= flow.reads.size() || writer >= flow.writes.size()) return Unsupported{"copy is outside the complete graph trace"};
  const auto* source = flow.read(writer, copy.source.index, copy.source.elements);
  const auto* target = flow.read(writer, copy.target.index, copy.target.elements);
  if (!source || !target || !writes_only(flow, writer, copy.target, target->view))
    return Unsupported{"copy does not have one exact target"};
  const auto first = channel_offset(target->view, full);
  if (!first || !dense_planes(source->view) || source->view.sizes != target->view.sizes)
    return Unsupported{"copy is not a complete channel-plane assignment"};
  if (source->view.sid == full.sid) return Unsupported{"self-copy needs overlap and snapshot handling"};
  if (source->producer && *source->producer >= writer) return Unsupported{"copy source is not available at its event"};
  return Assignment{writer, *source, target->view, *first, target->view.sizes[1]};
}

// Recover the requested logical value through the target's PRE-WRITE read.
// A partial alias return never supplies its parent's shape or allocation size.
inline Description describe(const step_graph::Dataflow& flow, const std::vector<Operation>& operations,
                            size_t consumer, const step_graph::Read& requested) {
  if (operations.size() != flow.reads.size() || flow.writes.size() != flow.reads.size() || consumer >= operations.size())
    return Unsupported{"incomplete graph semantics"};
  const auto* recorded = flow.read(consumer, requested.argument.index, requested.argument.elements);
  if (!recorded || !same_view(recorded->view, requested.view) || recorded->producer != requested.producer)
    return Unsupported{"read does not match its recorded writer and view"};
  const auto& full = requested.view;
  if (!dense_planes(full) || !step_graph::contiguous(full)) return Unsupported{"read is not a contiguous BF16 image"};
  Value value{full, 0, {}, {}};
  const step_graph::Read* previous = recorded;
  size_t before = consumer;
  for (;;) {
    if (!previous->producer || *previous->producer >= before) return Unsupported{"missing or unordered previous writer"};
    const size_t writer = *previous->producer;
    if (const auto* zero = std::get_if<Zero>(&operations.at(writer))) {
      const auto* target = flow.read(writer, zero->target.index, zero->target.elements);
      if (!target || !same_view(target->view, full) || !writes_only(flow, writer, zero->target, target->view))
        return Unsupported{"zero does not initialize the full requested view"};
      value.zero = writer;
      break;
    }
    const auto* copy = std::get_if<Copy>(&operations.at(writer));
    if (!copy) return Unsupported{"previous contents require an unsupported writer"};
    auto described = assignment(flow, writer, *copy, full);
    if (const auto* unsupported = std::get_if<Unsupported>(&described)) return *unsupported;
    auto copied = std::get<Assignment>(std::move(described));
    // Until device-version snapshots own this case, do not reread newer bytes.
    for (size_t node = writer + 1; node < consumer; ++node)
      for (const auto& write : flow.writes[node])
        if (write.view.sid == copied.source.view.sid) return Unsupported{"copy source changed and needs a saved version"};
    value.assignments.push_back(std::move(copied));
    previous = flow.read(writer, copy->target.index, copy->target.elements);
    before = writer;
  }
  std::reverse(value.assignments.begin(), value.assignments.end());
  for (size_t node = value.zero + 1; node <= consumer; ++node)
    for (const auto& read : flow.reads[node]) {
      if (read.view.sid != full.sid || (node == consumer && same_argument(read.argument, requested.argument))) continue;
      const bool own_target = std::any_of(value.assignments.begin(), value.assignments.end(), [&](const auto& assignment) {
        if (assignment.node != node) return false;
        const auto& copy = std::get<Copy>(operations[node]);
        return same_argument(read.argument, copy.target);
      });
      if (!own_target) value.observers.push_back({node, read});
    }
  return value;
}

using Catalogue = std::map<std::string, Operation>;
struct Initialization { Value value; Zero zero; Copy copy; };

// Describe the actual copy event, even if no later reader names its whole
// parent. The explicit zero argument supplies that view, never the alias return.
// Engine admission still owns tile bounds, source readiness and result roles.
inline std::variant<Initialization, Unsupported> initialize_copy(const step_graph::Graph& graph,
    const step_graph::Dataflow& flow, const Catalogue& catalogue, size_t writer) {
  if (flow.reads.size() != graph.size() || flow.writes.size() != graph.size() || writer >= graph.size())
    return Unsupported{"copy initialization needs the complete graph trace"};
  const auto copied = catalogue.find(graph[writer].op);
  const auto* copy = copied == catalogue.end() ? nullptr : std::get_if<Copy>(&copied->second);
  if (!copy) return Unsupported{"writer has no copy semantics"};
  const auto* target = flow.read(writer, copy->target.index, copy->target.elements);
  if (!target || !target->producer || *target->producer >= writer)
    return Unsupported{"copy initialization has no earlier basis"};
  const size_t basis = *target->producer;
  const auto initialized = catalogue.find(graph[basis].op);
  const auto* zero = initialized == catalogue.end() ? nullptr : std::get_if<Zero>(&initialized->second);
  if (!zero) return Unsupported{"copy initialization needs a direct zero basis"};
  const auto* parent = flow.read(basis, zero->target.index, zero->target.elements);
  if (!parent || !dense_planes(parent->view) || !step_graph::contiguous(parent->view) ||
      !writes_only(flow, basis, zero->target, parent->view))
    return Unsupported{"zero does not initialize the declared parent view"};
  auto described = assignment(flow, writer, *copy, parent->view);
  if (const auto* unsupported = std::get_if<Unsupported>(&described)) return *unsupported;
  Value value{parent->view, basis, {std::get<Assignment>(std::move(described))}, {}};
  for (size_t node = basis + 1; node <= writer; ++node)
    for (const auto& read : flow.reads[node])
      if (read.view.sid == value.view.sid && !(node == writer && same_argument(read.argument, copy->target)))
        value.observers.push_back({node, read});
  return Initialization{std::move(value), *zero, *copy};
}

struct Projection { size_t consumer; step_graph::Read read; Description description; };

// Candidate descriptions only. Neither unsupported candidates nor an empty
// list authorize skipping any graph node or changing its mutation deadline.
inline std::vector<Projection> project(const step_graph::Graph& graph, const step_graph::Dataflow& flow,
                                       const Catalogue& catalogue) {
  if (flow.reads.size() != graph.size() || flow.writes.size() != graph.size())
    throw std::invalid_argument("channel writes need the complete graph trace");
  std::vector<Operation> operations;
  operations.reserve(graph.size());
  for (const auto& node : graph) {
    const auto rule = catalogue.find(node.op);
    operations.push_back(rule == catalogue.end() ? Operation{Unknown{}} : rule->second);
  }
  std::vector<Projection> result;
  for (size_t node = 0; node < graph.size(); ++node)
    for (const auto& read : flow.reads[node]) {
      if (!read.producer) continue;
      if (*read.producer >= node) throw std::invalid_argument("channel write reader has an unordered producer");
      if (std::holds_alternative<Copy>(operations[*read.producer]))
        result.push_back({node, read, describe(flow, operations, node, read)});
    }
  return result;
}
}  // namespace channel_writes
