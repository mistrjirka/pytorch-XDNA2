#pragma once

#include "gradient_sources.h"
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace backward_inputs {
struct Tensor { size_t value; };
struct StageRows { size_t stage; int64_t channel; };
struct Merged {};
struct UpsampleSplit {};
using Source = std::variant<Tensor, StageRows, Merged, UpsampleSplit>;
struct Dense { size_t stage; bool prologue; };
struct Identity { Source source; bool prologue; size_t width_stage; };
using Input = std::variant<Dense, Identity>;
using Window = std::vector<Input>;
struct TransposedSplit {};
struct Plan {
  std::variant<Window, TransposedSplit> recipe;
  std::vector<gradient_source::Read> tensors;
  std::optional<size_t> gradient;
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
  gradient_source::Sum gradient;
  backward_inputs::Plan input_plan;
  std::vector<gradient_source::Finished> extras;  // retained finished gradient terms
  std::vector<size_t> sum_adds;                // every add of its gradient's sum (lazy results)
  bool extras_only = false;                    // FromOutside: no gradient of its own, only the extras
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

// TODO(B2): retained term lowerings must replace this legacy composition
// adapter. Execution already consumes its explicit sources, not Grad cases.
inline backward_inputs::Plan plan_backward_inputs(const std::vector<BackwardStage>& stages, size_t k) {
  using B = BackwardStage;
  using namespace backward_inputs;
  const auto& stage = stages.at(k);
  Plan plan;
  if (stage.kind == B::Bn || stage.kind == B::Up) return plan;
  if (stage.kind == B::Epi && stage.grad == B::FromDxT) {
    plan.recipe = TransposedSplit{};
    return plan;
  }
  auto& inputs = std::get<Window>(plan.recipe);
  const bool dense = stage.kind == B::Sum || stage.kind == B::Dx ||
                     (stage.kind == B::Epi && (stage.grad == B::FromDx || stage.grad == B::FromSkip));
  if (dense) {
    const bool prologue = ((stage.kind == B::Epi && stage.grad == B::FromDx) || stage.kind == B::Dx) &&
                          stages.at(size_t(stage.dz)).kind == B::Sum;
    inputs.push_back(Dense{size_t(stage.dz), prologue});
  }
  bool prologue = false;
  if (stage.kind == B::Epi) {
    prologue = stage.grad == B::FromDx2 || stage.grad == B::FromPool || stage.grad == B::FromUp || stage.grad == B::FromSlice;
    for (const auto& term : stage.extras)
      if (const auto* rows = std::get_if<gradient_source::StageRows>(&term.source))
        prologue = prologue || stages.at(size_t(rows->stage)).kind != B::Epi;
  }
  auto tensor = [&](gradient_source::Read read) {
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid backward tensor read");
    const size_t value = plan.tensors.size();
    plan.tensors.push_back(read);
    return Tensor{value};
  };
  const bool own_identity = stage.kind == B::Sum ||
                            (stage.kind == B::Epi && stage.grad != B::FromDx && !stage.extras_only);
  if (own_identity) {
    Source source;
    if (stage.grad == B::FromSlice) source = StageRows{size_t(stage.dz), stage.c0};
    else if (stage.kind == B::Sum || stage.grad == B::FromSkip || stage.grad == B::FromEpi)
      source = StageRows{size_t(stage.skip), 0};
    else if (stage.grad == B::FromOutside) {
      const auto read = stage.padd >= 0 ? gradient_source::Read{stage.padd, 0}
                                       : stage.gradient.root.value_or(gradient_source::Read{int(stage.node), 0});
      source = tensor(read);
      plan.gradient = std::get<Tensor>(source).value;
    } else if (stage.grad == B::FromDx2 || stage.grad == B::FromPool) source = Merged{};
    else if (stage.grad == B::FromUp) source = UpsampleSplit{};
    else throw std::invalid_argument("backward stage has no identity source");
    inputs.push_back(Identity{source, prologue, stage.grad == B::FromSlice ? size_t(stage.dz) : k});
  }
  for (const auto& term : stage.extras) {
    Source source;
    if (const auto* rows = std::get_if<gradient_source::StageRows>(&term.source))
      source = StageRows{size_t(rows->stage), rows->channel};
    else source = tensor({term.reader, term.operand});
    const auto* rows = std::get_if<gradient_source::StageRows>(&term.source);
    inputs.push_back(Identity{source, prologue, rows ? size_t(rows->stage) : k});
  }
  return plan;
}
