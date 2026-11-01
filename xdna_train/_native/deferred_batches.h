#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>
#include <stdexcept>
#include <utility>

namespace deferred_batches {
enum class Disposition { Planned, External, Later, Unrequested };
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
class Bound {
  Demand demand_;
  std::vector<uint64_t> external_;
 public:
  Bound(const Demand& demand, std::vector<uint64_t> external) : demand_(demand), external_(std::move(external)) {
    std::sort(external_.begin(), external_.end());
    external_.erase(std::unique(external_.begin(), external_.end()), external_.end());
  }
  Disposition classify(std::optional<uint64_t> producer, uint64_t job) const {
    const auto disposition = demand_.classify(producer);
    if (disposition == Disposition::External && !std::binary_search(external_.begin(), external_.end(), job))
      return Disposition::Unrequested;
    return disposition;
  }
};
}  // namespace deferred_batches
