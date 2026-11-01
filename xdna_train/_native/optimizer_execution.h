#pragma once

#include "adam_layout.h"
#include "deferred_batches.h"
#include <map>
#include <string>
#include <vector>

namespace optimizer_execution {
// Invocation metadata has no tensor/buffer owners. An empty parameter list
// is authoritative; absence of an invocation is the per-op compatibility path.
struct Invocation {
  std::string handler;
  std::vector<adam_layout::ParameterRequest> parameters;
  std::map<std::string, deferred_batches::Demand> batches;

  const deferred_batches::Demand* batch(const std::string& engine) const {
    const auto found = batches.find(engine);
    return found == batches.end() ? nullptr : &found->second;
  }
};
}  // namespace optimizer_execution
