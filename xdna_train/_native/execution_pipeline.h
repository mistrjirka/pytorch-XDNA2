#pragma once

#include <cstddef>
#include <map>

namespace execution_pipeline {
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
