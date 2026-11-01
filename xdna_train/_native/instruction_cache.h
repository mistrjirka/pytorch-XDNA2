#pragma once

#include "xrt_shim.h"
#include "program_kernel.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace instruction_cache {

struct Piece {
  ShimBo* bo = nullptr;
  size_t bytes = 0, words = 0;
};

struct Record {
  // Held from signature check through dispatch completion. Cache ownership
  // alone does not mean these BOs are in flight.
  std::mutex mutex;
  std::string program;
  std::optional<program_kernel::Identity> image;
  std::vector<uint64_t> sig;
  std::vector<Piece> pieces;
  uint64_t last = 0;
  bool uploaded() const {
    return !pieces.empty() && std::all_of(pieces.begin(), pieces.end(), [](const auto& piece) {
      return piece.bo && piece.words > 0;
    });
  }
  bool can_replay(const program_kernel::Identity& target, const std::vector<uint64_t>& signature) const {
    return uploaded() && image && *image == target && sig == signature;
  }
  bool has_buffers() const {
    return std::any_of(pieces.begin(), pieces.end(), [](const auto& piece) { return piece.bo != nullptr; });
  }
  void free() {
    for (auto& piece : pieces)
      if (piece.bo) shim_bo_free(piece.bo);
    pieces.clear();
    image.reset();
  }
  ~Record() { free(); }
};

struct Candidate {
  std::shared_ptr<Record> record;
  bool active_flush;
};

inline bool evict_completed(const std::vector<Candidate>& candidates, Record* submitting) {
  std::shared_ptr<Record> victim;
  std::unique_lock<std::mutex> victim_lock;
  bool victim_active = false;
  for (const auto& candidate : candidates) {
    const auto& record = candidate.record;
    // try_lock on a mutex this thread owns is undefined. A duplicate record
    // can also be the victim whose lock this loop already holds.
    if (!record || record.get() == submitting || record == victim) continue;
    std::unique_lock<std::mutex> busy(record->mutex, std::try_to_lock);
    if (!busy || !record->has_buffers()) continue;
    if (!victim || (victim_active && !candidate.active_flush) ||
        (candidate.active_flush == victim_active && record->last < victim->last)) {
      victim = record;
      victim_lock = std::move(busy);
      victim_active = candidate.active_flush;
    }
  }
  if (!victim) return false;
  victim->free();
  return true;
}

}  // namespace instruction_cache
