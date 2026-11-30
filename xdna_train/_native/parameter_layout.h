#pragma once

#include "adam_layout.h"
#include "parameter_matrix.h"
#include "gradient_sources.h"
#include "step_graph.h"
#include <map>
#include <tuple>
#include <utility>
#include <variant>

namespace parameter_layout {
struct Forward { int64_t stride2; parameter_matrix::Projection projection=parameter_matrix::Original{}; };
struct Dx { int64_t slot, stride2; parameter_matrix::Projection projection=parameter_matrix::Original{}; };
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
// Resolve both requested output formats before first-state allocation. Missing
// directions inherit the supplied recipe, not an unrelated runtime default.
inline adam_layout::StateLayout requested_state_layout(const adam_layout::StateLayout& initial, const Demand& demand,
                                                       const std::array<int64_t, 4>& taps) {
  return adam_layout::state_layout(initial.cin, initial.cout,
      demand.forward ? demand.forward->stride2 : initial.f_s2,
      demand.dx ? demand.dx->slot : initial.d_slot,
      demand.dx ? demand.dx->stride2 : initial.d_s2, taps);
}

inline bool linear_matrix_view(const step_graph::Tensor& view) {
  return view.xdna && view.dtype == "BFloat16" && view.offset == 0 && view.sizes.size() == 2 &&
      view.strides.size() == 2 && view.sizes[0] > 0 && view.sizes[1] > 0 &&
      view.strides[0] == view.sizes[1] && view.strides[1] == 1;
}
inline step_graph::Tensor pointwise_weight_view(step_graph::Tensor view) {
  if (!linear_matrix_view(view)) throw std::invalid_argument("weight is not a canonical Linear matrix");
  view.sizes.insert(view.sizes.end(), {1, 1});
  view.strides.insert(view.strides.end(), {1, 1});
  return view;
}
inline bool same_boundary_view(const step_graph::Tensor& a, const step_graph::Tensor& b) {
  if (linear_matrix_view(a)) return same_boundary_view(pointwise_weight_view(a), b);
  if (linear_matrix_view(b)) return same_boundary_view(a, pointwise_weight_view(b));
  return std::tie(a.sizes, a.strides, a.offset, a.dtype, a.xdna) == std::tie(b.sizes, b.strides, b.offset, b.dtype, b.xdna);
}
struct Boundary {
  uint64_t epoch;
  step_graph::Tensor view;
  Demand demand;
};
inline void record_boundary(std::optional<Boundary>& boundary, uint64_t epoch, const step_graph::Tensor& view,
                            const Packing& packing) {
  if (!boundary || boundary->epoch != epoch || !same_boundary_view(boundary->view, view)) {
    boundary = Boundary{epoch, view, {}};
    // Graph-local identities cannot cross flushes. The caller checks the
    // actual storage's weak owner and content epoch instead.
    boundary->view.sid = -1;
    boundary->view.pending = false;
  }
  boundary->demand.require(packing);
}
inline const Demand* boundary_demand(const std::optional<Boundary>& boundary, uint64_t epoch, const step_graph::Tensor& view) {
  return boundary && boundary->epoch == epoch && same_boundary_view(boundary->view, view) ? &boundary->demand : nullptr;
}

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
  void record(const Request& request) {
    if (linear_matrix_view(request.value.view)) {
      auto value = request.value;
      value.view = pointwise_weight_view(value.view);
      values[value].require(request.packing);
    } else values[request.value].require(request.packing);
  }
  const Demand* find(const step_graph::Read& value) const {
    // Normalize only the proven [N,K] -> [N,K,1,1] coefficient reshape.
    // The original full read stays on Request, and writer/SID remain in the key.
    if (linear_matrix_view(value.view)) {
      auto pointwise = value;
      pointwise.view = pointwise_weight_view(pointwise.view);
      return find(pointwise);
    }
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
