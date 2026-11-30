#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <compare>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace chain_packet_cache {
// Exact keys, not hashes. Native dependencies include weak storage identity,
// view, tensor version and publication epoch; constants use scalar bit patterns.
struct Key {
  std::vector<int64_t> words;
  template<class... T> void add(T... values) { (words.push_back(static_cast<int64_t>(values)), ...); }
  auto operator<=>(const Key&) const = default;
};

// Memoize disjoint fields within one packet layout. A failed write or sync
// invalidates every field, so a retry cannot publish a partially built packet.
// A null key is deliberately volatile (e.g. an object also written by a stage).
template<class Stamp> struct Fields {
  struct Signature {
    Key metadata;
    std::vector<Stamp> sources;
    bool operator==(const Signature&) const = default;
  };
  std::map<size_t, Signature> committed;
};

template<class Stamp> class Update {
  using State = Fields<Stamp>;
  using Signature = typename State::Signature;
  State& state_;
  std::map<size_t, Signature> next_;
  bool dirty_ = false, done_ = false;
public:
  explicit Update(State& state) : state_(state) {}
  Update(const Update&) = delete;
  ~Update() { if (dirty_ && !done_) state_.committed.clear(); }

  template<class Write> void field(size_t id, std::optional<Signature> key, Write&& write) {
    const auto old = state_.committed.find(id);
    if (!key || old == state_.committed.end() || !(old->second == *key)) {
      dirty_ = true;
      std::forward<Write>(write)();
    }
    if (key) next_.emplace(id, std::move(*key));
  }
  template<class Sync> void finish(Sync&& sync) {
    if (dirty_) std::forward<Sync>(sync)();
    state_.committed = std::move(next_);
    done_ = true;
  }
};

// Reusing an owned BO is safe only after every in-flight user has released it.
// The surrounding chain execution is serialized by the lazy graph lock.
template<class Buffer, class Stamp> class Cache {
public:
  struct Entry {
    std::shared_ptr<Buffer> owned;
    std::weak_ptr<Buffer> device;
    Fields<Stamp> fields;
    Key device_layout;
    uint64_t last = 0;
  };
  struct Packet {
    std::shared_ptr<Entry> entry;
    std::shared_ptr<Buffer> buffer;
  };
private:
  using Address = std::tuple<std::string, uintptr_t, Key, size_t>;
  std::map<Address, std::shared_ptr<Entry>> entries_;
  size_t bytes_ = 0;
  const size_t budget_;
  uint64_t clock_ = 0;

  void trim() {
    while (bytes_ > budget_ || entries_.size() > 8192) {
      auto victim = std::min_element(entries_.begin(), entries_.end(), [](const auto& a, const auto& b) {
        return a.second->last < b.second->last;
      });
      if (victim->second->owned) bytes_ -= std::get<3>(victim->first);
      entries_.erase(victim);
    }
  }
public:
  explicit Cache(size_t budget) : budget_(budget) {}
  template<class Allocate>
  Packet owned(const char* kind, uintptr_t identity, Key layout, size_t bytes, Allocate&& allocate) {
    auto& slot = entries_[{kind, identity, std::move(layout), bytes}];
    if (slot && (slot->owned.use_count() != 1 || slot.use_count() != 1)) {
      auto entry = std::make_shared<Entry>();
      return {entry, allocate(bytes)};
    }
    if (!slot) {
      try {
        auto entry = std::make_shared<Entry>();
        entry->owned = allocate(bytes);
        slot = std::move(entry);
        bytes_ += bytes;
      } catch (...) {
        // Keep trim() from encountering a null entry after a failed allocation.
        std::erase_if(entries_, [](const auto& entry) { return !entry.second; });
        throw;
      }
    }
    slot->last = ++clock_;
    Packet packet{slot, slot->owned};
    trim();
    return packet;
  }

  // The producer owns the BO; the cache never prolongs its lifetime. Different
  // consumer layouts of the same view invalidate one another's host fields.
  Packet device(Key layout, const std::shared_ptr<Buffer>& buffer) {
    const Address address{"", reinterpret_cast<uintptr_t>(buffer.get()), {}, 0};
    auto& slot = entries_[address];
    // Store the layout as a separate entry tag, not a field signature: a new
    // layout can place a host field over a previous layout's field.
    if (!slot || slot->device.lock() != buffer || slot->device_layout != layout) {
      slot = std::make_shared<Entry>();
      slot->device = buffer;
      slot->device_layout = std::move(layout);
    }
    slot->last = ++clock_;
    Packet packet{slot, buffer};
    trim();
    return packet;
  }
};
}  // namespace chain_packet_cache
