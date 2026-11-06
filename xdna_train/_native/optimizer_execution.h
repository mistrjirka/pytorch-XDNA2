#pragma once

#include "adam_layout.h"
#include "program_stream.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "step_graph.h"
#include <memory>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace parameter_layout { class Demands; }

namespace program_selection { struct Program; }

namespace optimizer_execution {
struct StateInputs {
  step_graph::Read parameter, first_moment, second_moment;
};
struct ParameterRequest {
  size_t index;
  program_stream::Required<adam_layout::StateLayout> initial;
  StateInputs inputs;

  ParameterRequest(size_t index, program_stream::Required<adam_layout::StateLayout> initial, StateInputs inputs)
      : index(index), initial(std::move(initial)), inputs(std::move(inputs)) {}
};

inline program_stream::Required<adam_layout::StateLayout> require_state(adam_layout::StateLayout layout,
                                                                       const program_stream::Catalogue& catalogue) {
  auto selection = catalogue.select("adam", std::nullopt);
  return {std::move(layout), std::move(selection.needs)};
}
inline ParameterRequest state_request(size_t index, program_stream::Required<adam_layout::StateLayout> initial,
                                      const step_graph::Dataflow& flow, size_t node,
                                      const step_graph::Argument& parameter, const step_graph::Argument& first,
                                      const step_graph::Argument& second) {
  const auto* p = flow.read(node, parameter.index, parameter.elements);
  const auto* m = flow.read(node, first.index, first.elements);
  const auto* v = flow.read(node, second.index, second.elements);
  if (!p || !m || !v) throw std::invalid_argument("optimizer state input read is missing");
  return {index, std::move(initial), {*p, *m, *v}};
}

// A parameter the 3x3 state layout cannot hold (a bias, a BatchNorm
// parameter, a 1x1 / 4x4 / narrow weight): stepped in the call's flat arena.
struct FlatRequest {
  size_t index;
  StateInputs inputs;
};
inline FlatRequest flat_request(size_t index, const step_graph::Dataflow& flow, size_t node,
                                const step_graph::Argument& parameter, const step_graph::Argument& first,
                                const step_graph::Argument& second) {
  const auto* p = flow.read(node, parameter.index, parameter.elements);
  const auto* m = flow.read(node, first.index, first.elements);
  const auto* v = flow.read(node, second.index, second.elements);
  if (!p || !m || !v) throw std::invalid_argument("optimizer state input read is missing");
  return {index, {*p, *m, *v}};
}

inline const ParameterRequest* parameter_request(const std::vector<ParameterRequest>& parameters, size_t index) {
  const auto found = std::lower_bound(parameters.begin(), parameters.end(), index,
      [](const ParameterRequest& request, size_t at) { return request.index < at; });
  return found != parameters.end() && found->index == index ? &*found : nullptr;
}

struct ExternalGradient {};
struct DwGradient { uint64_t producer; };
struct ValueGradient { uint64_t producer; };
using GradientSource = std::variant<ExternalGradient, DwGradient, ValueGradient>;
struct Gradient {
  size_t parameter;
  step_graph::Argument argument;
  GradientSource source;
};

template <class Output>
GradientSource gradient_source(const step_graph::Dataflow& flow, size_t node,
                               const step_graph::Argument& argument, Output&& output) {
  const auto* read = flow.read(node, argument.index, argument.elements);
  if (!read) throw std::invalid_argument("optimizer gradient read is missing");
  if (!read->producer) return ExternalGradient{};
  const auto producer = *read->producer;
  if (producer >= flow.writes.size()) throw std::invalid_argument("optimizer gradient writer is outside the graph");
  if (const auto slot = output(producer)) {
    size_t matches = 0;
    bool declared = false;
    for (const auto& write : flow.writes[producer]) {
      if (write.view.sid != read->view.sid) continue;
      ++matches;
      if (const auto* origin = std::get_if<step_graph::Output>(&write.origin)) declared = origin->index == *slot;
    }
    if (matches == 1 && declared) return DwGradient{producer};
  }
  return ValueGradient{producer};
}

inline const Gradient* gradient_request(const std::vector<Gradient>& gradients, size_t parameter) {
  const auto found = std::lower_bound(gradients.begin(), gradients.end(), parameter,
      [](const Gradient& gradient, size_t index) { return gradient.parameter < index; });
  return found != gradients.end() && found->parameter == parameter ? &*found : nullptr;
}

inline bool permits_state_gradient(const GradientSource& source, const deferred_jobs::Inputs& inputs, uint64_t id) {
  const auto* known = std::get_if<deferred_jobs::Known>(&inputs);
  if (!known) return false;
  for (const auto& job : known->jobs) {
    if (job.id != id) continue;
    if (std::holds_alternative<ExternalGradient>(source)) return true;
    const auto* dw = std::get_if<DwGradient>(&source);
    return dw && job.producer && *job.producer == dw->producer;
  }
  return false;
}

enum class Origin { Captured, SingleOp };

// Invocation metadata has no tensor/buffer owners. An empty parameter list
// is authoritative for both captured and single-op plans.
struct Invocation {
  std::string handler;
  std::vector<ParameterRequest> parameters;
  std::map<std::string, deferred_batches::Demand> batches;
  std::vector<step_graph::Argument> writes;
  std::vector<Gradient> gradients;
  std::shared_ptr<parameter_layout::Demands> packing;
  Origin origin = Origin::Captured;
  // Per parameter request, from the whole-step choice. Empty: compatibility image.
  std::vector<std::shared_ptr<const program_selection::Program>> programs;
  // Parameters of the flat arena, by index (sorted).
  std::vector<FlatRequest> flat;
  // The flat arena's program from the whole-step choice. Null: compatibility image.
  std::shared_ptr<const program_selection::Program> flat_program;

  const deferred_batches::Demand* batch(const std::string& engine) const {
    const auto found = batches.find(engine);
    return found == batches.end() ? nullptr : &found->second;
  }
};

// The original recipe outlives this node execution. Preparation binds actual
// input jobs before engine admission, including an empty current-graph scope.
struct BoundInvocation {
  const Invocation& recipe;
  std::shared_ptr<const deferred_batches::Bound> dw;

  BoundInvocation(const Invocation& recipe, std::shared_ptr<const deferred_batches::Bound> dw)
      : recipe(recipe), dw(std::move(dw)) {
    if (!this->dw) throw std::invalid_argument("optimizer invocation needs bound inputs");
  }
};
}  // namespace optimizer_execution
