#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instruction_cache {
// Idle byte budget for immutable instruction templates. Active submissions
// retain leases even if another program evicts their cache entries. Disk
// (verified source/image/key) remains the authority after eviction.
class Templates {
 public:
  struct Words : std::vector<uint32_t> {
    using std::vector<uint32_t>::vector;
    Words(const Words&) = delete;
    Words& operator=(const Words&) = delete;
    // A reload after template eviction conservatively invalidates patched BOs.
    const uint64_t generation = ++next_generation;
   private:
    inline static std::atomic<uint64_t> next_generation{0};
  };
  using Lease = std::shared_ptr<const Words>;
  explicit Templates(size_t budget) : budget_(budget) {}

  Lease find(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(key);
    if (found == entries_.end()) return {};
    recent_.splice(recent_.begin(), recent_, found->second.recent);
    return found->second.words;
  }

  Lease remember(const std::string& key, Lease words) {
    if (!words || words->empty()) throw std::invalid_argument("missing instruction template");
    const size_t bytes = words->capacity() * sizeof(uint32_t);
    if (bytes > budget_) return words;
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto found = entries_.find(key); found != entries_.end()) {
      recent_.splice(recent_.begin(), recent_, found->second.recent);
      return found->second.words;
    }
    while (bytes > budget_ - bytes_) {
      const auto oldest = entries_.find(recent_.back());
      bytes_ -= oldest->second.bytes;
      entries_.erase(oldest);
      recent_.pop_back();
    }
    recent_.push_front(key);
    try { entries_.emplace(key, Entry{words, bytes, recent_.begin()}); }
    catch (...) { recent_.pop_front(); throw; }
    bytes_ += bytes;
    return words;
  }

  size_t bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return bytes_;
  }

 private:
  struct Entry { Lease words; size_t bytes; std::list<std::string>::iterator recent; };
  mutable std::mutex mutex_;
  const size_t budget_;
  size_t bytes_ = 0;
  std::list<std::string> recent_;
  std::unordered_map<std::string, Entry> entries_;
};
}  // namespace instruction_cache
