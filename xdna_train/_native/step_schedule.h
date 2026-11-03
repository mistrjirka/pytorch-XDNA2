#pragma once

#include "execution_pipeline.h"
#include "program_stream.h"

#include <map>
#include <vector>

namespace step_schedule {
using Kernels = std::vector<program_stream::ScheduledKernel>;
struct Declarations {
  std::multimap<size_t, Kernels> submissions;
  std::map<size_t, Kernels> producers;   // deferred work a node registers, run by a later consumer
  std::map<size_t, Kernels> optimizers;  // every planned optimizer, empty selections included
};

// One kernel list for the whole step, before any source exists. Deferred work
// joins the optimizer that consumes it, or its own batch start after the last
// producer. A program split is not implied by any of these positions.
// `offsets` receives each submission's first index, in submissions iteration order.
inline Kernels compose(const execution_pipeline::Timeline& timeline, const Declarations& declared,
                       std::vector<size_t>* offsets = nullptr) {
  Kernels schedule, pending;
  const auto append = [&](const Kernels& kernels) { schedule.insert(schedule.end(), kernels.begin(), kernels.end()); };
  const auto drain = [&] {
    append(pending);
    pending.clear();
  };
  for (const auto& event : timeline) {
    if (const auto* prepared = std::get_if<execution_pipeline::Prepared>(&event)) {
      const auto range = declared.submissions.equal_range(prepared->node);
      for (auto entry = range.first; entry != range.second; ++entry) {
        if (offsets) offsets->push_back(schedule.size());
        append(entry->second);
      }
    } else if (const auto* node = std::get_if<execution_pipeline::Node>(&event)) {
      if (const auto optimizer = declared.optimizers.find(node->node); optimizer != declared.optimizers.end()) {
        drain();
        append(optimizer->second);
      }
      if (const auto producer = declared.producers.find(node->node); producer != declared.producers.end())
        pending.insert(pending.end(), producer->second.begin(), producer->second.end());
    } else {
      drain();
    }
  }
  // A later reader still runs this work. Absence from a batch does not remove it.
  drain();
  return schedule;
}
}  // namespace step_schedule
