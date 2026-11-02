#pragma once

#include "adam_layout.h"
#include "gradient_sources.h"
#include "step_graph.h"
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
