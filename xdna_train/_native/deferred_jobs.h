#pragma once

#include <algorithm>
#include <cstdint>
#include <variant>
#include <vector>

namespace deferred_jobs {
struct Opaque {};
struct Known { std::vector<uint64_t> jobs; };
using Inputs = std::variant<Opaque, Known>;
// Empty known inputs mean no dW prerequisites, not that the callback has no work.
inline Inputs merge(const std::vector<Inputs>& inputs) {
  Known result;
  for (const auto& input : inputs) {
    const auto* known = std::get_if<Known>(&input);
    if (!known) return Opaque{};
    result.jobs.insert(result.jobs.end(), known->jobs.begin(), known->jobs.end());
  }
  std::sort(result.jobs.begin(), result.jobs.end());
  result.jobs.erase(std::unique(result.jobs.begin(), result.jobs.end()), result.jobs.end());
  return result;
}
}  // namespace deferred_jobs
