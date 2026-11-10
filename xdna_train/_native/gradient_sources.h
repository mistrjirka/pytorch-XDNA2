#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <stdexcept>
#include <variant>

namespace gradient_source {

// Reader/operand identifies the original tensor, including slices and the
// inputs of prerequisite computations. Keep graph order for execution, while
// catalogue form matching uses a separately sorted key.
struct Read { int reader = -1, operand = -1; };
struct Term {
  std::string kind;
  int reader, operand;
};
struct Sum {
  std::vector<Term> terms;
  std::vector<int> adds;
  // A fallback can read the finished sum instead of executing its leaves.
  std::optional<Read> root;
};
inline std::string form_key(const std::vector<Term>& terms) {
  std::vector<std::string> kinds;
  for (const auto& term : terms) kinds.push_back(term.kind);
  std::sort(kinds.begin(), kinds.end());
  std::string key;
  for (const auto& kind : kinds) key += (key.empty() ? "" : "+") + kind;
  return key;
}

struct Outside {};
struct StageRows {
  int stage;
  int64_t channel;
};
struct Finished {
  int reader, operand;
  std::variant<Outside, StageRows> source;
};

inline Finished finished(int reader, int operand, int stage = -1, int64_t channel = 0) {
  if (reader < 0 || operand < 0 || stage < -1 || channel < 0 || (stage < 0 && channel != 0))
    throw std::invalid_argument("invalid finished gradient source");
  if (stage >= 0) return {reader, operand, StageRows{stage, channel}};
  return {reader, operand, Outside{}};
}

// A producer outside this submission is read through the original tensor
// operand, which already contains its channel slice. Do not apply it twice.
inline Finished localize(Finished term, int stage) {
  if (stage < -1) throw std::invalid_argument("invalid local gradient producer");
  if (auto* rows = std::get_if<StageRows>(&term.source)) {
    if (stage >= 0) rows->stage = stage;
    else term.source = Outside{};
  }
  return term;
}

// Selected inputs are execution data. Original Sum leaves remain provenance:
// matching can instead select a finished root or a prerequisite's result.
struct DxOperands {
  Read gradient, input, weight;
  int64_t channel = 0;
};
inline DxOperands dx_operands(int convolution, int64_t channel = 0) {
  return {{convolution, 0}, {convolution, 1}, {convolution, 2}, channel};
}
inline void validate_dx_operands(const DxOperands& operands) {
  for (const auto& read : {operands.gradient, operands.input, operands.weight})
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid backward dX operand");
  if (operands.channel < 0 || operands.channel % 128)
    throw std::invalid_argument("backward dX channel is not block aligned");
}
// stage < 0: the dX of a finished gradient (operands.gradient read as a
// tensor: a loss gradient, no backward stage before the conv).
struct Dense { int stage; bool prologue; DxOperands operands; };
struct StageRead { StageRows rows; bool producer_width; };
struct PoolDx {
  Read gradient, input, indices;
  int64_t kernel = 0;
};
struct PhaseDx {
  DxOperands primary;
  std::optional<DxOperands> shortcut;
  int64_t kernel = 0;
};
struct Merged { std::variant<PhaseDx, PoolDx> prerequisite; };
struct UpsampleSplit { std::variant<DxOperands, Read> source; };
struct Upsample { UpsampleSplit input; };
inline void validate_upsample_input(const UpsampleSplit& input) {
  if (const auto* dx = std::get_if<DxOperands>(&input.source)) validate_dx_operands(*dx);
  else {
    const auto read = std::get<Read>(input.source);
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid finished upsample input");
  }
}
struct Identity {
  std::variant<Read, StageRead, Merged, UpsampleSplit> source;
};
struct Window {
  std::vector<std::variant<Dense, Identity>> inputs;
  bool prologue = false;
};
// phases: the phase run writes dY's phases (every position, the padding 0)
// instead of the split, and the rows are attached to dY, where the transposed
// conv's dW reads them in place (dw_operand_geometry::TransposedPhases).
struct TransposedSplit { DxOperands operands; bool phases = false; };
using Selected = std::variant<Window, TransposedSplit, Upsample>;

inline Window identity(Identity source, bool prologue = false) {
  return {{source}, prologue};
}
inline Window dense(int stage, bool prologue, DxOperands operands) {
  return {{Dense{stage, prologue, operands}}, false};
}

inline bool identity_only(const Selected& selected) {
  const auto* window = std::get_if<Window>(&selected);
  if (!window) return false;
  for (const auto& input : window->inputs) {
    const auto* identity = std::get_if<Identity>(&input);
    if (!identity || (!std::holds_alternative<Read>(identity->source) &&
                      !std::holds_alternative<StageRead>(identity->source))) return false;
  }
  return true;
}

namespace detail {
struct ExternalReads {
  std::vector<Read> reads;
  void operator()(Read read) {
    if (read.reader < 0 || read.operand < 0) throw std::invalid_argument("invalid external gradient read");
    reads.push_back(read);
  }
  void operator()(const DxOperands& dx) {
    validate_dx_operands(dx);
    (*this)(dx.gradient);
    (*this)(dx.weight);
  }
  void operator()(const Dense& dense) {
    validate_dx_operands(dense.operands);
    (*this)(dense.operands.weight);
    if (dense.stage < 0) (*this)(dense.operands.gradient);
  }
  void operator()(const StageRead&) {}  // Required stage links carry these rows.
  void operator()(const PhaseDx& phase) {
    (*this)(phase.primary);
    if (phase.shortcut) (*this)(*phase.shortcut);
  }
  void operator()(const PoolDx& pool) {
    (*this)(pool.gradient);
    (*this)(pool.indices);
  }
  void operator()(const Merged& merged) { std::visit(*this, merged.prerequisite); }
  void operator()(const UpsampleSplit& upsample) { std::visit(*this, upsample.source); }
  void operator()(const Identity& identity) { std::visit(*this, identity.source); }
  void operator()(const Window& window) {
    for (const auto& input : window.inputs) std::visit(*this, input);
  }
  void operator()(const TransposedSplit& split) { (*this)(split.operands); }
  void operator()(const Upsample& upsample) { (*this)(upsample.input); }
};
}  // namespace detail
// Shape-only input reads do not consume data. Outside extras still do, even
// when the primary gradient is a local row view or a finished upsample input.
inline std::vector<Read> external_reads(const Selected& selected, const std::vector<Finished>& extras) {
  detail::ExternalReads collect;
  std::visit(collect, selected);
  for (const auto& term : extras)
    if (std::holds_alternative<Outside>(term.source)) collect(Read{term.reader, term.operand});
  return std::move(collect.reads);
}

template <class Index>
Selected localize(Selected selected, Index index) {
  auto stage = [&](int global) {
    const int local = index(global);
    if (local < 0) throw std::invalid_argument("selected gradient producer is outside its submission");
    return local;
  };
  if (auto* window = std::get_if<Window>(&selected))
    for (auto& input : window->inputs) {
      if (auto* dense = std::get_if<Dense>(&input)) {
        if (dense->stage >= 0) dense->stage = stage(dense->stage);
      }
      else if (auto* rows = std::get_if<StageRead>(&std::get<Identity>(input).source))
        rows->rows.stage = stage(rows->rows.stage);
    }
  return selected;
}

}  // namespace gradient_source
