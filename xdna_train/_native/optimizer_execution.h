#pragma once

#include "adam_layout.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "step_graph.h"
#include <map>
#include <string>
#include <vector>

namespace optimizer_execution {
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

// Invocation metadata has no tensor/buffer owners. An empty parameter list
// is authoritative; absence of an invocation is the per-op compatibility path.
struct Invocation {
  std::string handler;
  std::vector<adam_layout::ParameterRequest> parameters;
  std::map<std::string, deferred_batches::Demand> batches;
  std::vector<step_graph::Argument> writes;
  std::vector<Gradient> gradients;

  const deferred_batches::Demand* batch(const std::string& engine) const {
    const auto found = batches.find(engine);
    return found == batches.end() ? nullptr : &found->second;
  }
};
}  // namespace optimizer_execution
