#pragma once

#include "gradient_sources.h"
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace backward_mask {
struct Relu {};
struct Leaky { float slope; };
struct Linear {};
struct Plan {
  gradient_source::Read input;
  std::variant<Relu, Leaky, Linear> operation;

  gradient_source::Read read() const {
    if (input.reader < 0 || input.operand < 0) throw std::invalid_argument("invalid backward mask read");
    return input;
  }
  bool relu() const { return std::holds_alternative<Relu>(operation); }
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
struct Dense { size_t stage; bool prologue; gradient_source::DxOperands operands; };
struct Identity { Source source; bool prologue; size_t width_stage; };
using Input = std::variant<Dense, Identity>;
using Window = std::vector<Input>;
struct TransposedSplit { gradient_source::DxOperands operands; };
struct Plan {
  std::variant<Window, TransposedSplit, Upsample> recipe;
  std::vector<gradient_source::Read> tensors;
  std::optional<size_t> gradient;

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
}  // namespace backward_inputs

struct BackwardStage {
  // Dx, Up: step_plan::Kind::Dx / Up (node: the conv / upsample backward;
  // conv: that conv backward).
  enum Kind { Epi, Bn, Sum, Dx, Up } kind = Epi;
  // FromEpi (step_plan::Grad::FromEpi): node is its BatchNorm backward, skip
  // the Epi stage whose gradient it sums against that BatchNorm's input.
  enum Grad { FromDx, FromSkip, FromOutside, FromDx2, FromEpi, FromPool, FromUp, FromSlice, FromDxT } grad = FromOutside;
  size_t node = 0;           // the activation / BatchNorm backward node, the Sum's add node
  size_t conv = 0;           // FromDx, FromSkip, FromDx2: the conv backward node; FromPool: the pool backward
  int padd = -1;             // FromPool, FromDx2, FromOutside: the add of its gradient and an outside one
  gradient_source::Selected gradient_inputs;
  std::optional<backward_mask::Plan> mask;
  backward_inputs::Plan input_plan;
  std::vector<gradient_source::Finished> extras;  // retained finished gradient terms
  std::vector<size_t> sum_adds;                // every add of its gradient's sum (lazy results)
  int conv2 = -1;            // FromDx2: the 1x1 stride-2 conv backward added to it (add: that add)
  int up = -1;               // FromUp: the upsample backward
  int64_t c0 = 0;            // FromDx, FromUp, FromSlice: the first dX channel its gradient reads (step_plan::Stage::c0)
  bool dx_rows = false;      // FromUp, Up: its dX a Dx stage's rows (the conv's result)
  size_t add = 0;            // FromSkip: the add node
  int dz = -1, skip = -1;    // Epi, Sum: the Bn stage of the conv's dY, the skip's Epi stage
  int src = -1;              // Bn: the Epi stage of its gradient
  int consumer = -1;         // Epi: the Bn stage reading its result
};
struct BackwardChain {
  std::vector<BackwardStage> stages;
  std::string program;
};

// The planner retains selected primitive inputs when a catalogue form matches.
// Grad remains for legacy lazy-result policy, not input or mask preparation.
inline backward_inputs::Plan plan_backward_inputs(const std::vector<BackwardStage>& stages, size_t k) {
  using namespace backward_inputs;
  const auto& stage = stages.at(k);
  Plan plan;
  if (const auto* split = std::get_if<gradient_source::TransposedSplit>(&stage.gradient_inputs)) {
    gradient_source::validate_dx_operands(split->operands);
    if (split->operands.channel) throw std::invalid_argument("unsupported transposed backward channel slice");
    plan.recipe = TransposedSplit{split->operands};
    return plan;
  }
  if (const auto* up = std::get_if<gradient_source::Upsample>(&stage.gradient_inputs)) {
    gradient_source::validate_upsample_input(up->input);
    plan.recipe = Upsample{up->input};
    return plan;
  }
  const auto& selected = std::get<gradient_source::Window>(stage.gradient_inputs);
  bool prologue = selected.prologue;
  if (stage.kind == BackwardStage::Epi)
    for (const auto& term : stage.extras)
      if (const auto* rows = std::get_if<gradient_source::StageRows>(&term.source))
        prologue = prologue || stages.at(size_t(rows->stage)).kind != BackwardStage::Epi;
  auto tensor = [&](gradient_source::Read read) {
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid backward tensor read");
    const size_t value = plan.tensors.size();
    plan.tensors.push_back(read);
    return Tensor{value};
  };
  auto& inputs = std::get<Window>(plan.recipe);
  for (const auto& input : selected.inputs) {
    if (const auto* dense = std::get_if<gradient_source::Dense>(&input)) {
      if (dense->stage < 0 || size_t(dense->stage) >= stages.size())
        throw std::invalid_argument("invalid backward dense producer");
      const auto& operands = dense->operands;
      gradient_source::validate_dx_operands(operands);
      inputs.push_back(Dense{size_t(dense->stage), dense->prologue, operands});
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
