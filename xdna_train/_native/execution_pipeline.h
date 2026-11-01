#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace execution_pipeline {
struct Prepared { size_t node; };
struct Node { size_t node; };
struct Batch { size_t node; std::string engine; };
using Event = std::variant<Prepared, Node, Batch>;
using Timeline = std::vector<Event>;
inline Timeline timeline(size_t nodes, std::vector<size_t> before, std::vector<Batch> after) {
  std::sort(before.begin(), before.end());
  before.erase(std::unique(before.begin(), before.end()), before.end());
  for (size_t node : before)
    if (node >= nodes) throw std::invalid_argument("submission event is outside the graph");
  for (const auto& batch : after)
    if (batch.node >= nodes || batch.engine.empty()) throw std::invalid_argument("invalid batch event");
  std::stable_sort(after.begin(), after.end(), [](const auto& a, const auto& b) { return a.node < b.node; });
  Timeline events;
  const auto limit = events.max_size();
  if (before.size() > limit || after.size() > limit - before.size() || nodes > limit - before.size() - after.size())
    throw std::length_error("execution timeline is too large");
  events.reserve(nodes + before.size() + after.size());
  size_t submission = 0, batch = 0;
  for (size_t node = 0; node < nodes; ++node) {
    if (submission < before.size() && before[submission] == node) {
      events.push_back(Prepared{node});
      ++submission;
    }
    events.push_back(Node{node});
    while (batch < after.size() && after[batch].node == node) events.push_back(after[batch++]);
  }
  return events;
}

template <class Execution>
bool run(Execution& execution) {
  if (!execution.prepare_data()) return false;
  execution.lower();
  if (!execution.load_programs() || !execution.run_prerequisites()) return false;
  if (!execution.host_objects() || !execution.bind()) return false;
  execution.dispatch();
  execution.results();
  return true;
}
template <class Owner, class Run>
void run_submissions_at(std::multimap<size_t, Owner>& prepared, size_t event, Run&& run) {
  auto entry = prepared.lower_bound(event);
  while (entry != prepared.end() && entry->first == event) {
    if (entry->second) run(entry->second);
    entry = prepared.erase(entry);
  }
}
}  // namespace execution_pipeline
