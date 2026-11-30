#pragma once

#include "xrt_shim.h"
#include "program_kernel.h"
#include <algorithm>
#include <atomic>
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

// The same rolling-BO reservation serves host staging limits and driver
// instruction-cache pressure. The retained piece is never a replay image.
template<class Allocate, class Release>
bool reserve_rolling(std::vector<Piece>& pieces, size_t maximum, Allocate&& allocate, Release&& release) {
  if (pieces.size()!=1 || !pieces.front().bo || pieces.front().bytes<maximum) {
    for (auto& piece:pieces) if (piece.bo) release(piece.bo);
    pieces.clear();pieces.resize(1);
    pieces.front().bo=allocate(maximum);
    if (!pieces.front().bo) return false;
    pieces.front().bytes=maximum;
  }
  pieces.front().words=0;
  return true;
}

// No dispatch starts until storage preparation succeeds. If the resident list
// cannot fit, release its completed buffers and reserve one maximum-sized piece.
// This is cache pressure, not evidence for a program or computation split.
template<class Allocate, class Release, class Upload>
bool prepare_instruction_uploads(std::vector<Piece>& pieces, bool& stream_uploads,
                                 const std::vector<std::vector<uint32_t>>& chunks,
                                 Allocate&& allocate, Release&& release, Upload&& upload) {
  auto discard=[&](Piece& piece) {
    if (piece.bo) release(piece.bo);
    piece={};
  };
  if (chunks.size() <= 1) stream_uploads=false;
  if (!stream_uploads) {
    while (pieces.size()>chunks.size()) { discard(pieces.back());pieces.pop_back(); }
    pieces.resize(chunks.size());
    for (size_t i=0;i<chunks.size();++i) {
      auto& piece=pieces[i];const size_t bytes=chunks[i].size()*sizeof(uint32_t);
      if (!piece.bo || piece.bytes<bytes) {
        discard(piece);
        piece.bo=allocate(bytes);
        if (!piece.bo) {stream_uploads=true;break;}
        piece.bytes=bytes;
      }
      piece.words=0;
      upload(piece.bo,chunks[i]);
      piece.words=chunks[i].size();
    }
    if (!stream_uploads) return true;
  }
  size_t maximum=0;
  for (const auto& chunk:chunks) maximum=std::max(maximum,chunk.size()*sizeof(uint32_t));
  return reserve_rolling(pieces, maximum, allocate, release);
}

// The caller holds the instruction/context leases. execute_and_wait must finish
// the current command before its rolling buffer can be overwritten.
template<class Upload, class Execute>
void dispatch_instructions(std::vector<Piece>& pieces, bool stream_uploads,
                           const std::vector<std::vector<uint32_t>>& chunks,
                           Upload&& upload, Execute&& execute_and_wait) {
  if (stream_uploads) {
    for (const auto& chunk:chunks) {
      auto& piece=pieces.at(0);
      upload(piece.bo,chunk);
      piece.words=chunk.size();
      execute_and_wait(piece);
    }
  } else for (const auto& piece:pieces) execute_and_wait(piece);
}

enum class ReplayMiss { EmptyRecord, Rolling, PressureEviction, Image, BindingMismatch, Count };

class ResidentBudget {
  const size_t limit_;
  std::atomic<size_t> used_{0};
 public:
  explicit ResidentBudget(size_t limit) : limit_(limit) {}
  size_t used() const { return used_.load(std::memory_order_relaxed); }
  bool reserve(size_t bytes) {
    auto used = this->used();
    while (bytes <= limit_ - used) {
      if (used_.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed)) return true;
    }
    return false;
  }
  void release(size_t bytes) { used_.fetch_sub(bytes, std::memory_order_relaxed); }
};

struct Record {
  // Held from signature check through dispatch completion. Cache ownership
  // alone does not mean these BOs are in flight.
  std::mutex mutex;
  std::string program;
  std::optional<program_kernel::Identity> image;
  std::vector<uint64_t> sig;
  std::vector<Piece> pieces;
  bool stream_uploads = false;  // a rolling piece is not the complete cached list
  uint64_t last = 0;
  // The process budget outlives its arenas. Each nonempty piece accounts for
  // its BO even while a dispatch lease temporarily keeps the arena alive.
  ResidentBudget* budget = nullptr;
  std::vector<std::vector<uint64_t>> bindings;
  explicit Record(ResidentBudget* budget = nullptr) : budget(budget) {}
  bool uploaded() const {
    return !pieces.empty() && std::all_of(pieces.begin(), pieces.end(), [](const auto& piece) {
      return piece.bo && piece.words > 0;
    });
  }
  bool can_replay(const program_kernel::Identity& target, const std::vector<uint64_t>& signature) const {
    return !stream_uploads && uploaded() && image && *image == target && sig == signature;
  }
  bool has_buffers() const {
    return std::any_of(pieces.begin(), pieces.end(), [](const auto& piece) { return piece.bo != nullptr; });
  }
  void evict(Piece& piece) {
    if (!piece.bo) return;
    shim_bo_free(piece.bo);
    if (budget) budget->release(piece.bytes);
    piece.bo = nullptr;  // preserve words to distinguish eviction from no admission
  }
  bool evict_one() {
    for (auto it = pieces.rbegin(); it != pieces.rend(); ++it)
      if (it->bo) { evict(*it); return true; }
    return false;
  }
  void free() {
    for (auto& piece : pieces) evict(piece);
    pieces.clear();
    bindings.clear();
    image.reset();
  }
  ~Record() { free(); }
};

// The caller holds the record from inspection through the final wait. A miss
// materializes exactly one piece; an oversized submission can retain a prefix
// without staging all its words or rotating every cached BO out on each pass.
// Reserve the transient BO before any graph effect. Driver pressure may force
// eviction of even this record's completed BOs, but never an in-flight BO.
template<class Validate, class Build, class Allocate, class TryAllocate, class Upload, class Execute, class Miss>
bool dispatch_replay(Record& record, const program_kernel::Identity& image,
                     const std::vector<size_t>& words, std::vector<std::vector<uint64_t>> bindings,
                     Validate&& validate, Build&& build, Allocate&& allocate, TryAllocate&& try_allocate,
                     Upload&& upload, Execute&& execute_and_wait, Miss&& miss, size_t& hits) {
  const bool empty = !record.image;
  const bool same_image = !empty && *record.image == image;
  if (!same_image) record.free();
  while (record.pieces.size() > words.size()) {
    record.evict(record.pieces.back()); record.pieces.pop_back();
  }
  record.pieces.resize(words.size());
  record.bindings.resize(words.size());
  record.image = image;
  std::vector<std::optional<ReplayMiss>> why(words.size());
  size_t maximum_miss = 0, maximum = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    const size_t bytes = words[i] * sizeof(uint32_t);
    maximum = std::max(maximum, bytes);
    auto& piece = record.pieces[i];
    if (!same_image || record.bindings[i] != bindings[i]) {
      why[i] = empty || (same_image && record.bindings[i].empty()) ? ReplayMiss::EmptyRecord :
          !same_image ? ReplayMiss::Image : ReplayMiss::BindingMismatch;
      validate(i);
      record.evict(piece);
      piece = {};
      record.bindings[i] = std::move(bindings[i]);
    } else if (!piece.bo) why[i] = piece.words ? ReplayMiss::PressureEviction : ReplayMiss::Rolling;
    if (!piece.bo) maximum_miss = std::max(maximum_miss, bytes);
  }
  struct Transient {
    Piece piece;
    ~Transient() { if (piece.bo) shim_bo_free(piece.bo); }
  } transient;
  if (maximum_miss) {
    transient.piece.bo = allocate(maximum_miss);
    if (!transient.piece.bo && record.evict_one()) {
      maximum_miss = maximum;
      do { transient.piece.bo = allocate(maximum_miss); }
      while (!transient.piece.bo && record.evict_one());
    }
    if (!transient.piece.bo) return false;
  }
  hits = 0;
  bool driver_pressure = false, streamed = false;
  for (size_t i = 0; i < words.size(); ++i) {
    auto& piece = record.pieces[i];
    if (piece.bo) { execute_and_wait(piece); ++hits; continue; }
    const size_t bytes = words[i] * sizeof(uint32_t);
    const auto chunk = build(i);
    bool admitted = false;
    if (!driver_pressure && record.budget && record.budget->reserve(bytes)) {
      Piece resident{nullptr, bytes, words[i]};
      try {
        resident.bo = try_allocate(bytes);
        if (resident.bo) upload(resident.bo, chunk);
      } catch (...) {
        if (resident.bo) shim_bo_free(resident.bo);
        record.budget->release(bytes);
        throw;
      }
      if (resident.bo) {
        piece = resident;
        admitted = true;
      } else {
        record.budget->release(bytes);
        driver_pressure = true;
      }
    }
    auto reason=why[i].value_or(ReplayMiss::PressureEviction);
    if (!admitted && driver_pressure && reason==ReplayMiss::Rolling) reason=ReplayMiss::PressureEviction;
    miss(reason);
    if (admitted) execute_and_wait(piece);
    else {
      transient.piece.words = words[i];
      upload(transient.piece.bo, chunk);
      execute_and_wait(transient.piece);
      streamed = true;
    }
  }
  record.stream_uploads = streamed;
  return true;
}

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
  return victim->evict_one();
}

}  // namespace instruction_cache
