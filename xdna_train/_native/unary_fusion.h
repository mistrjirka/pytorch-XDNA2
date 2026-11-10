#pragma once
#include "program_coordination.h"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace unary_fusion {
// A node's logical outputs stay together, including log-sigmoid's value and
// saved buffer. The producer's raw Copy occupies one of the four drain slots.
struct Group { size_t stage, outputs; };
struct QueueOverflow { size_t required, capacity; };
using Rejection = std::variant<QueueOverflow, program_partition::Rejected>;
struct Detached { Group group; Rejection reason; };
struct Partition { std::vector<Group> fused; std::vector<Detached> separate; };

// A compatible verified superset is sufficient. Only an exact, checked
// rejection permits defusion. Missing work or a compiler error is not proof.
inline std::optional<Rejection> resource_rejection(const program_coordination::Plan& plan,
    const program_stream::Catalogue& catalogue, const program_partition::Requirement& needs) {
  if (std::holds_alternative<program_partition::Ready>(plan.choice.result)) return std::nullopt;
  if (!std::holds_alternative<program_partition::Infeasible>(plan.choice.result))
    throw std::logic_error("unary fusion has unresolved compiler work");
  const auto exact = plan.cached.find(catalogue.request_json(needs));
  if (exact == plan.cached.end()) throw std::logic_error("unary fusion lacks exact resource evidence");
  const auto* rejected = std::get_if<program_partition::Rejected>(&exact->second.outcome.result);
  if (!rejected || rejected->capacity <= 0 || rejected->required <= rejected->capacity)
    throw std::logic_error("unary fusion lacks a verified resource overflow");
  return *rejected;
}

template <class Check>
Partition partition(std::vector<Group> groups, Check check) {
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!groups[i].outputs || groups[i].outputs > 3)
      throw std::invalid_argument("unary node outputs do not fit a materialize pass");
    for (size_t j = 0; j < i; ++j)
      if (groups[j].stage == groups[i].stage) throw std::invalid_argument("duplicate unary export node");
  }
  Partition result{std::move(groups), {}};
  while (!result.fused.empty()) {
    size_t outputs = 1;  // the producer's raw rows
    for (const auto& group : result.fused) {
      if (outputs > SIZE_MAX - group.outputs) throw std::overflow_error("unary export count overflow");
      outputs += group.outputs;
    }
    const std::optional<Rejection> reason = outputs > 4
        ? std::optional<Rejection>{QueueOverflow{outputs, 4}} : check(result.fused);
    if (!reason) break;
    result.separate.push_back({result.fused.back(), *reason});
    result.fused.pop_back();
  }
  std::reverse(result.separate.begin(), result.separate.end());
  return result;
}
}  // namespace unary_fusion
