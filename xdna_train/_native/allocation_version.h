#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

namespace allocation_version {
struct Identity {};
struct Stamp {
  std::weak_ptr<const Identity> identity;
  uint64_t epoch;

  Stamp(const std::shared_ptr<const Identity>& identity, uint64_t epoch) : identity(identity), epoch(epoch) {
    if (!identity) throw std::invalid_argument("allocation stamp needs an identity");
  }
  bool matches(const std::shared_ptr<const Identity>& current, uint64_t current_epoch) const {
    const auto saved = identity.lock();
    return saved && saved == current && epoch == current_epoch;
  }
};
inline bool matches(const std::optional<Stamp>& stamp, const std::shared_ptr<const Identity>& identity, uint64_t epoch) {
  return stamp && stamp->matches(identity, epoch);
}
}  // namespace allocation_version
