#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace scheduled_values {
template <class Key, class Value>
class Store {
  struct Entry {
    std::set<size_t> consumers;
    std::optional<Value> value;
  };
  std::map<Key, Entry> entries;
  std::map<size_t, std::set<Key>> uses;
public:
  void require(Key key, size_t consumer) {
    entries[key].consumers.insert(consumer);
    uses[consumer].insert(key);
  }
  bool wanted(Key key) const { return entries.count(key) != 0; }
  bool publish(Key key, Value value) {
    const auto entry = entries.find(key);
    if (entry == entries.end() || entry->second.value) return false;
    entry->second.value = std::move(value);
    return true;
  }
  const Value* find(Key key) const {
    const auto entry = entries.find(key);
    return entry != entries.end() && entry->second.value ? &*entry->second.value : nullptr;
  }
  void complete(size_t consumer) {
    const auto use = uses.find(consumer);
    if (use == uses.end()) return;
    for (const auto& key : use->second) {
      const auto entry = entries.find(key);
      entry->second.consumers.erase(consumer);
      if (entry->second.consumers.empty()) entries.erase(entry);
    }
    uses.erase(use);
  }
};
}  // namespace scheduled_values
