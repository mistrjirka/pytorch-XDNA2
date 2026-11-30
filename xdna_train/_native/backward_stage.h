#pragma once

#include "gradient_sources.h"
#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace backward_mask {
struct Relu {};
struct Leaky { float slope; };
struct Linear {};
// tanh / sigmoid backward from the saved output (input reads it): a tagged
// unary export of the identity pass instead of the legacy epilogue.
enum class Derivative { Tanh, Sigmoid };
struct Unary { Derivative derivative; };
// input names the original x. The independently versioned buffer is required,
// not an alternative saved output or permission to recompute exp(-abs(x)).
struct LogSigmoid { gradient_source::Read buffer; };
struct Plan {
  gradient_source::Read input;
  std::variant<Relu, Leaky, Linear, Unary, LogSigmoid> operation;

  gradient_source::Read read() const {
    if (input.reader < 0 || input.operand < 0) throw std::invalid_argument("invalid backward mask read");
    return input;
  }
  bool relu() const { return std::holds_alternative<Relu>(operation); }
  const Unary* unary() const { return std::get_if<Unary>(&operation); }
  const LogSigmoid* log_sigmoid() const { return std::get_if<LogSigmoid>(&operation); }
  bool tagged() const { return unary() || log_sigmoid(); }
  std::optional<gradient_source::Read> buffer_read() const {
    if (const auto* saved=log_sigmoid()) {
      if (saved->buffer.reader<0 || saved->buffer.operand<0)
        throw std::invalid_argument("invalid log-sigmoid buffer read");
      return saved->buffer;
    }
    return std::nullopt;
  }
  float slope() const {
    if (const auto* leaky = std::get_if<Leaky>(&operation)) return leaky->slope;
    return relu() ? 0.f : 1.f;
  }
};
}  // namespace backward_mask

namespace backward_inputs {
struct Tensor { size_t value; };
struct StageRows { size_t stage; int64_t channel; };
struct Merged { gradient_source::Merged declaration; };
struct UpsampleSplit { gradient_source::UpsampleSplit declaration; };
struct Upsample { gradient_source::UpsampleSplit input; };
using Source = std::variant<Tensor, StageRows, Merged, UpsampleSplit>;
// tensor: the gradient is a finished tensor (stage unused), not a stage's rows.
struct Dense { size_t stage; bool prologue; gradient_source::DxOperands operands; std::optional<Tensor> tensor; };
struct Identity { Source source; bool prologue; size_t width_stage; };
using Input = std::variant<Dense, Identity>;
using Window = std::vector<Input>;
struct TransposedSplit { gradient_source::DxOperands operands; bool phases = false; };  // gradient_source::TransposedSplit
struct Plan {
  std::variant<Window, TransposedSplit, Upsample> recipe;
  std::vector<gradient_source::Read> tensors;
  std::optional<size_t> gradient;

  const Identity* finished_identity() const {
    const auto* window=std::get_if<Window>(&recipe);
    if (!window || window->size()!=1) return nullptr;
    const auto* identity=std::get_if<Identity>(&window->front());
    return identity && (std::holds_alternative<Tensor>(identity->source) ||
                        std::holds_alternative<StageRows>(identity->source)) ? identity : nullptr;
  }
  const Upsample* upsample_stage() const { return std::get_if<Upsample>(&recipe); }
  const gradient_source::UpsampleSplit* upsample() const {
    if (const auto* stage = upsample_stage()) return &stage->input;
    const auto* window = std::get_if<Window>(&recipe);
    const gradient_source::UpsampleSplit* found = nullptr;
    if (window)
      for (const auto& input : *window)
        if (const auto* identity = std::get_if<Identity>(&input))
          if (const auto* split = std::get_if<UpsampleSplit>(&identity->source)) {
            if (found) throw std::invalid_argument("backward window has multiple upsample prerequisites");
            found = &split->declaration;
          }
    return found;
  }
  const gradient_source::DxOperands* upsample_dx() const {
    const auto* input = upsample();
    return input ? std::get_if<gradient_source::DxOperands>(&input->source) : nullptr;
  }

  const TransposedSplit* transposed() const { return std::get_if<TransposedSplit>(&recipe); }

  const gradient_source::Merged* merged() const {
    const auto* window = std::get_if<Window>(&recipe);
    const gradient_source::Merged* found = nullptr;
    if (window)
      for (const auto& input : *window)
        if (const auto* identity = std::get_if<Identity>(&input))
          if (const auto* merged = std::get_if<Merged>(&identity->source)) {
            if (found) throw std::invalid_argument("backward window has multiple merged prerequisites");
            found = &merged->declaration;
          }
    return found;
  }
  const gradient_source::PoolDx* pool() const {
    const auto* source = merged();
    return source ? std::get_if<gradient_source::PoolDx>(&source->prerequisite) : nullptr;
  }
  const gradient_source::PhaseDx* phase() const {
    const auto* source = merged();
    return source ? std::get_if<gradient_source::PhaseDx>(&source->prerequisite) : nullptr;
  }

  const Dense* dense() const {
    const auto* window = std::get_if<Window>(&recipe);
    const Dense* found = nullptr;
    if (window)
      for (const auto& input : *window)
        if (const auto* value = std::get_if<Dense>(&input)) {
          if (found) throw std::invalid_argument("backward window has multiple dense weight operands");
          found = value;
        }
    return found;
  }
};
inline bool requires_window_prologue(const Plan& plan) {
  if (plan.transposed()) return true;  // The split's unwritten pads need masking.
  const auto* window = std::get_if<Window>(&plan.recipe);
  if (!window || window->empty()) throw std::invalid_argument("normal backward window needs selected inputs");
  return std::any_of(window->begin(), window->end(), [](const Input& input) {
    return std::visit([](const auto& value) { return value.prologue; }, input);
  });
}
}  // namespace backward_inputs

// Deferred host readers need either the original op or only its dW work.
enum class LazyResult { ConvDx, Add, PoolDx, Op, DwOnly };
namespace backward_results {
struct Deferred { int node; LazyResult kind; };
struct NoNode {};
struct DxRows {};
struct Rows {};
struct EpilogueRows {};
// The rows go to the node's out= argument (tanh_backward.grad_input).
struct OutRows {};
struct BatchNormRows {};
using Publication = std::variant<NoNode, DxRows, Rows, EpilogueRows, BatchNormRows, OutRows>;
struct Plan {
  Publication publication;
  std::vector<Deferred> deferred;
};
// Selected sources, not original sum leaves, own the work replaced by fusion.
struct Recipe {
  Publication publication;
  std::vector<Deferred> before_inputs, sources;
};
inline Plan compose(const Recipe& recipe, const std::vector<gradient_source::Finished>& extras,
                    const std::vector<int>& sums) {
  Plan plan{recipe.publication, {}};
  auto append = [&](Deferred effect) {
    if (effect.node < 0) throw std::invalid_argument("backward result has an invalid graph node");
    plan.deferred.push_back(effect);
  };
  for (const auto& effect : recipe.before_inputs) append(effect);
  for (const auto& term : extras) append({term.reader, LazyResult::Add});
  for (int node : sums) append({node, LazyResult::Add});
  for (const auto& effect : recipe.sources) append(effect);
  return plan;
}
inline int before_node(int node, const Plan& plan) {
  if (node < 0) throw std::invalid_argument("backward result has an invalid deadline node");
  for (const auto& effect : plan.deferred) node = std::min(node, effect.node);
  return node;
}
inline const char* publication_name(const Publication& publication) {
  if (std::holds_alternative<NoNode>(publication)) return "none";
  if (std::holds_alternative<DxRows>(publication)) return "dx";
  if (std::holds_alternative<Rows>(publication)) return "rows";
  if (std::holds_alternative<EpilogueRows>(publication)) return "epilogue";
  if (std::holds_alternative<OutRows>(publication)) return "out";
  return "batch_norm";
}
inline const char* deferred_name(LazyResult kind) {
  switch (kind) {
    case LazyResult::ConvDx: return "conv_dx";
    case LazyResult::Add: return "add";
    case LazyResult::PoolDx: return "pool_dx";
    case LazyResult::Op: return "op";
    case LazyResult::DwOnly: return "dw_only";
  }
  throw std::invalid_argument("invalid deferred result kind");
}
}  // namespace backward_results

struct BackwardStage {
  std::string handler;  // Catalogue ID, resolved by the runtime owner.
  size_t node = 0;
  gradient_source::Selected gradient_inputs;
  std::optional<backward_mask::Plan> mask;
  backward_inputs::Plan input_plan;
  backward_results::Plan results;
  std::vector<gradient_source::Finished> extras;
  int src = -1;       // Bn: the Epi stage of its gradient
  int consumer = -1;  // Epi: the Bn stage reading its result
};
struct BackwardChain {
  std::vector<BackwardStage> stages;
  std::string program;
};

// The planner retains selected primitive inputs when a catalogue form matches.
// Legacy matching/result-policy adaptation remains in the pure step planner.
inline backward_inputs::Plan plan_backward_inputs(const std::vector<BackwardStage>& stages, size_t k) {
  using namespace backward_inputs;
  const auto& stage = stages.at(k);
  Plan plan;
  if (const auto* split = std::get_if<gradient_source::TransposedSplit>(&stage.gradient_inputs)) {
    gradient_source::validate_dx_operands(split->operands);
    if (split->operands.channel) throw std::invalid_argument("unsupported transposed backward channel slice");
    plan.recipe = TransposedSplit{split->operands, split->phases};
    return plan;
  }
  if (const auto* up = std::get_if<gradient_source::Upsample>(&stage.gradient_inputs)) {
    gradient_source::validate_upsample_input(up->input);
    plan.recipe = Upsample{up->input};
    return plan;
  }
  const auto& selected = std::get<gradient_source::Window>(stage.gradient_inputs);
  const bool prologue = selected.prologue;
  auto tensor = [&](gradient_source::Read read) {
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid backward tensor read");
    const size_t value = plan.tensors.size();
    plan.tensors.push_back(read);
    return Tensor{value};
  };
  auto& inputs = std::get<Window>(plan.recipe);
  for (const auto& input : selected.inputs) {
    if (const auto* dense = std::get_if<gradient_source::Dense>(&input)) {
      const auto& operands = dense->operands;
      gradient_source::validate_dx_operands(operands);
      if (dense->stage < 0) {
        if (plan.gradient) throw std::invalid_argument("multiple primary backward tensor reads");
        const auto value = tensor(operands.gradient);
        plan.gradient = value.value;
        inputs.push_back(Dense{0, dense->prologue, operands, value});
        continue;
      }
      if (size_t(dense->stage) >= stages.size())
        throw std::invalid_argument("invalid backward dense producer");
      inputs.push_back(Dense{size_t(dense->stage), dense->prologue, operands, std::nullopt});
      continue;
    }
    const auto& selected_source = std::get<gradient_source::Identity>(input).source;
    Source source;
    size_t width = k;
    if (const auto* rows = std::get_if<gradient_source::StageRead>(&selected_source)) {
      if (rows->rows.stage < 0 || size_t(rows->rows.stage) >= stages.size() || rows->rows.channel < 0)
        throw std::invalid_argument("invalid backward row producer");
      source = StageRows{size_t(rows->rows.stage), rows->rows.channel};
      if (rows->producer_width) width = size_t(rows->rows.stage);
    } else if (const auto* read = std::get_if<gradient_source::Read>(&selected_source)) {
      if (plan.gradient) throw std::invalid_argument("multiple primary backward tensor reads");
      source = tensor(*read);
      plan.gradient = std::get<Tensor>(source).value;
    } else if (const auto* merged = std::get_if<gradient_source::Merged>(&selected_source)) {
      if (const auto* pool = std::get_if<gradient_source::PoolDx>(&merged->prerequisite)) {
        for (const auto& read : {pool->gradient, pool->input, pool->indices})
          if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid backward pool operand");
        if (pool->kernel != 2 && pool->kernel != 3) throw std::invalid_argument("unsupported backward pool kernel");
      } else {
        const auto& phase = std::get<gradient_source::PhaseDx>(merged->prerequisite);
        gradient_source::validate_dx_operands(phase.primary);
        if (phase.shortcut) gradient_source::validate_dx_operands(*phase.shortcut);
        if ((phase.kernel != 3 && phase.kernel != 4) || (phase.shortcut && phase.kernel != 3) ||
            phase.primary.channel || (phase.shortcut && phase.shortcut->channel))
          throw std::invalid_argument("unsupported backward phase composition");
      }
      source = Merged{*merged};
    } else {
      const auto& split = std::get<gradient_source::UpsampleSplit>(selected_source);
      gradient_source::validate_upsample_input(split);
      source = UpsampleSplit{split};
    }
    inputs.push_back(Identity{source, prologue, width});
  }
  for (const auto& term : stage.extras) {
    Source source;
    if (const auto* rows = std::get_if<gradient_source::StageRows>(&term.source))
      source = StageRows{size_t(rows->stage), rows->channel};
    else source = tensor({term.reader, term.operand});
    const auto* rows = std::get_if<gradient_source::StageRows>(&term.source);
    inputs.push_back(Identity{source, prologue, rows ? size_t(rows->stage) : k});
  }
  plan.dense();  // This window controller packs one dense matrix per output block.
  plan.merged();
  plan.upsample();
  return plan;
}
