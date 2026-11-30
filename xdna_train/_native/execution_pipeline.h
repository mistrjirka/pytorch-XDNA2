#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace execution_pipeline {
struct Cost {
  uint64_t executions=0, submissions=0, actions=0, dispatch_pieces=0, instruction_bytes=0, replays=0;
  uint64_t replayed_pieces=0;
  std::map<std::string, uint64_t> replay_misses;
};
inline std::mutex cost_mutex;
inline std::map<std::string, Cost> costs;
inline thread_local const char* cost_label = nullptr;
inline void cost_submission(const char* label, size_t actions, bool standalone) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  auto& cost = costs[label];
  if (standalone) ++cost.executions;
  ++cost.submissions;
  cost.actions += actions;
}
inline void cost_upload(const char* label, size_t bytes) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  costs[label].instruction_bytes += bytes;
}
inline void cost_dispatch(const char* label) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  ++costs[label].dispatch_pieces;
}
inline void cost_replay(const char* label) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  ++costs[label].replays;
}
inline void cost_replay_pieces(const char* label, size_t count) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  costs[label].replayed_pieces += count;
}
inline void cost_replay_miss(const char* label, const char* reason, size_t count) {
  std::lock_guard<std::mutex> lock(cost_mutex);
  costs[label].replay_misses[reason] += count;
}
struct CostScope {
  const char* previous;
  explicit CostScope(const char* label) : previous(cost_label) {
    cost_label = label;
    if (label) { std::lock_guard<std::mutex> lock(cost_mutex); ++costs[label].executions; }
  }
  ~CostScope() { cost_label = previous; }
};
template<class Execution>
auto execution_label(const Execution& e, int) -> decltype(e.contract.prepare_label) { return e.contract.prepare_label; }
template<class Execution>
const char* execution_label(const Execution&, long) { return nullptr; }
struct ParentRss { long long anon_kb = -1, shmem_kb = -1; };
inline ParentRss parent_rss() {
  ParentRss rss;
  if (auto* file = std::fopen("/proc/self/status", "r")) {
    char line[256];
    while (std::fgets(line, sizeof(line), file)) {
      if (std::sscanf(line, "RssAnon: %lld kB", &rss.anon_kb) == 1) continue;
      if (std::sscanf(line, "RssShmem: %lld kB", &rss.shmem_kb) == 1) break;
    }
    std::fclose(file);
  }
  return rss;
}
template <class Execution>
auto debug_phase(const Execution& execution, const char* phase, int)
    -> decltype(execution.contract.what, execution.stream.size(), void()) {
  if (!std::getenv("XDNA_LAZY_GRAPH_DEBUG")) return;
  const auto rss = parent_rss();
  std::fprintf(stderr, "torch-xdna2: executor %s %s streams=%zu RssAnon=%lld kB RssShmem=%lld kB\n",
               execution.contract.what, phase, execution.stream.size(), rss.anon_kb, rss.shmem_kb);
}
template <class Execution>
void debug_phase(const Execution&, const char*, long) {}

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
  CostScope cost_scope(execution_label(execution, 0));
  debug_phase(execution, "before prepare_data", 0);
  if (!execution.prepare_data()) return false;
  execution.lower();
  debug_phase(execution, "enter load_programs", 0);
  if (!execution.load_programs() || !execution.run_prerequisites()) return false;
  if (!execution.host_objects() || !execution.bind()) return false;
  execution.dispatch();
  execution.results();
  return true;
}
template <class Owner, class Match>
auto find_submission_at(std::multimap<size_t, Owner>& prepared, size_t event, Match&& match) {
  const auto [first, last] = prepared.equal_range(event);
  for (auto entry = first; entry != last; ++entry)
    if (match(entry->second)) return entry;
  return prepared.end();
}

template <class Owner, class Run, class Reserved>
void run_submissions_at(std::multimap<size_t, Owner>& prepared, size_t event, Run&& run, Reserved&& reserved) {
  auto entry = prepared.lower_bound(event);
  while (entry != prepared.end() && entry->first == event) {
    if (reserved(entry->second)) { ++entry; continue; }
    if (entry->second) run(entry->second);
    entry = prepared.erase(entry);
  }
}
template <class Owner, class Run>
void run_submissions_at(std::multimap<size_t, Owner>& prepared, size_t event, Run&& run) {
  run_submissions_at(prepared,event,std::forward<Run>(run),[](const auto&) { return false; });
}
}  // namespace execution_pipeline
