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

// First composed index of each owner, since deferred work lands at its consumer.
struct Positions {
  std::vector<size_t> submissions;  // in Declarations::submissions iteration order
  std::map<size_t, size_t> producers, optimizers;
};

// One kernel list for the whole step, before any source exists. Deferred work
// joins the optimizer that consumes it, or its own batch start after the last
// producer. A program split is not implied by any of these positions.
inline Kernels compose(const execution_pipeline::Timeline& timeline, const Declarations& declared,
                       Positions* positions = nullptr) {
  Kernels schedule;
  std::vector<std::pair<size_t, const Kernels*>> pending;
  const auto append = [&](const Kernels& kernels) { schedule.insert(schedule.end(), kernels.begin(), kernels.end()); };
  const auto drain = [&] {
    for (const auto& [node, kernels] : pending) {
      if (positions) positions->producers[node] = schedule.size();
      append(*kernels);
    }
    pending.clear();
  };
  for (const auto& event : timeline) {
    if (const auto* prepared = std::get_if<execution_pipeline::Prepared>(&event)) {
      const auto range = declared.submissions.equal_range(prepared->node);
      for (auto entry = range.first; entry != range.second; ++entry) {
        if (positions) positions->submissions.push_back(schedule.size());
        append(entry->second);
      }
    } else if (const auto* node = std::get_if<execution_pipeline::Node>(&event)) {
      if (const auto optimizer = declared.optimizers.find(node->node); optimizer != declared.optimizers.end()) {
        drain();
        if (positions) positions->optimizers[node->node] = schedule.size();
        append(optimizer->second);
      }
      if (const auto producer = declared.producers.find(node->node); producer != declared.producers.end())
        pending.emplace_back(node->node, &producer->second);
    } else {
      drain();
    }
  }
  // A later reader still runs this work. Absence from a batch does not remove it.
  drain();
  return schedule;
}
}  // namespace step_schedule
