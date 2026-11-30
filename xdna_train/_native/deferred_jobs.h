#pragma once

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace deferred_jobs {
// A result's typed storage is separate from scheduling prerequisites. Readers
// inherit Inputs only. A conversion must explicitly describe its own value.
struct DeviceValue {
  virtual ~DeviceValue() = default;
  // A successful host copy need not invalidate an independently stamped
  // device representation. Computation results still retire by default.
  virtual bool retain_after_host_read() const noexcept { return false; }
};
struct Opaque {};
struct Job { uint64_t id; std::optional<uint64_t> producer; };
struct Known { std::vector<Job> jobs; };
using Inputs = std::variant<Opaque, Known>;
// Empty known inputs mean no dW prerequisites, not that the callback has no work.
inline Inputs merge(const std::vector<Inputs>& inputs) {
  Known result;
  for (const auto& input : inputs) {
    const auto* known = std::get_if<Known>(&input);
    if (!known) return Opaque{};
    result.jobs.insert(result.jobs.end(), known->jobs.begin(), known->jobs.end());
  }
  std::sort(result.jobs.begin(), result.jobs.end(), [](const Job& a, const Job& b) { return a.id < b.id; });
  for (size_t i = 1; i < result.jobs.size(); ++i)
    if (result.jobs[i-1].id == result.jobs[i].id && result.jobs[i-1].producer != result.jobs[i].producer)
      throw std::invalid_argument("conflicting deferred job producer identities");
  result.jobs.erase(std::unique(result.jobs.begin(), result.jobs.end(),
      [](const Job& a, const Job& b) { return a.id == b.id; }), result.jobs.end());
  return result;
}
template <class Accept>
bool matches_producers(const Inputs& inputs, Accept&& accept) {
  const auto* known = std::get_if<Known>(&inputs);
  return known && !known->jobs.empty() && std::all_of(known->jobs.begin(), known->jobs.end(), [&](const Job& job) {
    return job.producer && accept(*job.producer);
  });
}
}  // namespace deferred_jobs
