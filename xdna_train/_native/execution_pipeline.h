#pragma once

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
}  // namespace execution_pipeline
