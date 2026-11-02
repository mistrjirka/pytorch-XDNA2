#pragma once

#include "adam_layout.h"
#include "gradient_sources.h"
#include "step_graph.h"
#include <map>
#include <tuple>
#include <utility>
#include <variant>

namespace parameter_layout {
struct Forward { int64_t stride2; };
struct Dx { int64_t slot, stride2; };
using Packing = std::variant<Forward, Dx>;
struct Request {
  gradient_source::Read weight;
  Packing packing;
  step_graph::Read value;
};

struct Demand {
  std::optional<Forward> forward;
  std::optional<Dx> dx;

  void require(const Packing& packing) {
    if (const auto* f = std::get_if<Forward>(&packing)) forward = *f;
    else dx = std::get<Dx>(packing);
  }
};
struct ValueLess {
  bool operator()(const step_graph::Read& a, const step_graph::Read& b) const {
    return std::tie(a.view.sid, a.producer, a.view.offset, a.view.sizes, a.view.strides, a.view.dtype, a.view.xdna) <
           std::tie(b.view.sid, b.producer, b.view.offset, b.view.sizes, b.view.strides, b.view.dtype, b.view.xdna);
  }
};
// Only the event thread writes this per-flush metadata. Argument paths and
// readiness are not value identity. Incompatible multi-layout consumers still
// need planner-selected output variants, rather than this legacy last-use rule.
class Demands {
  std::map<step_graph::Read, Demand, ValueLess> values;
public:
  void record(const Request& request) { values[request.value].require(request.packing); }
  const Demand* find(const step_graph::Read& value) const {
    const auto found = values.find(value);
    return found == values.end() ? nullptr : &found->second;
  }
};

inline const Request* packing_request(const std::vector<Request>& requests, gradient_source::Read weight) {
  const Request* found = nullptr;
  for (const auto& request : requests) {
    if (request.weight.reader != weight.reader || request.weight.operand != weight.operand) continue;
    if (found) throw std::invalid_argument("parameter layout weight read is ambiguous");
    found = &request;
  }
  return found;
}

inline Request request(const step_graph::Dataflow& flow, gradient_source::Read weight, Packing packing) {
  if (weight.reader < 0 || weight.operand < 0) throw std::invalid_argument("parameter layout weight read is missing");
  const auto* value = flow.read(size_t(weight.reader), size_t(weight.operand));
  if (!value) throw std::invalid_argument("parameter layout weight value is missing");
  return {weight, std::move(packing), *value};
}
inline Request forward(const step_graph::Dataflow& flow, gradient_source::Read weight, bool stride2, bool split, bool bias) {
  return request(flow, weight, Forward{stride2 ? 1 | (split ? 2 : 0) | (bias ? 4 : 0) : 0});
}
inline Request dense_dx(const step_graph::Dataflow& flow, gradient_source::Read weight, bool prologue) {
  return request(flow, weight, Dx{prologue ? adam_layout::kSlot : 9, 0});
}
inline Request phase_dx(const step_graph::Dataflow& flow, gradient_source::Read weight, int64_t shortcut_chunks) {
  return request(flow, weight, Dx{adam_layout::kSlot, adam_layout::layout_sum(1, adam_layout::layout_product(2, shortcut_chunks))});
}
}  // namespace parameter_layout
