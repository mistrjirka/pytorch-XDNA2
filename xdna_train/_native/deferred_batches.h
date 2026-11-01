#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>
#include <stdexcept>
#include <utility>

namespace deferred_batches {
enum class Disposition { Planned, External, Later };
class Demand {
  std::vector<uint64_t> scope_, available_;
 public:
  Demand(std::vector<uint64_t> scope, std::vector<uint64_t> available)
      : scope_(std::move(scope)), available_(std::move(available)) {
    for (auto* values : {&scope_, &available_}) {
      std::sort(values->begin(), values->end());
      values->erase(std::unique(values->begin(), values->end()), values->end());
    }
    if (!std::includes(scope_.begin(), scope_.end(), available_.begin(), available_.end()))
      throw std::invalid_argument("batch demand is outside its invocation scope");
  }
  Disposition classify(std::optional<uint64_t> producer) const {
    if (!producer || !std::binary_search(scope_.begin(), scope_.end(), *producer)) return Disposition::External;
    return std::binary_search(available_.begin(), available_.end(), *producer) ? Disposition::Planned : Disposition::Later;
  }
};
}  // namespace deferred_batches
