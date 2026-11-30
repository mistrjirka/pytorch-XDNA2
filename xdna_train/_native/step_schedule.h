#pragma once

#include "execution_pipeline.h"
#include "program_stream.h"

#include <functional>
#include <map>
#include <vector>

namespace step_schedule {
using Kernels = std::vector<program_stream::ScheduledKernel>;
struct Optimizer {
  Kernels before_claims, update;
};
struct Producer {
  // Mutable inputs become immutable at registration, not at deferred dispatch.
  Kernels registration, deferred;
};
struct Declarations {
  std::multimap<size_t, Kernels> submissions;
  std::map<size_t, Producer> producers;
  std::map<size_t, Optimizer> optimizers;  // empty selections still own preparation and their batch
};

struct OptimizerPosition { size_t before_claims, update; };
struct ProducerPosition { size_t registration, deferred; };
// First composed index of each owner, since deferred work lands at its consumer.
struct Positions {
  std::vector<size_t> submissions;  // in Declarations::submissions iteration order
  std::map<size_t, ProducerPosition> producers;
  std::map<size_t, OptimizerPosition> optimizers;
};

// One kernel list for the whole step, before any source exists. Deferred work
// joins the optimizer that consumes it, or its own batch start after the last
// producer. A program split is not implied by any of these positions.
template <class Output, class Append>
inline Output compose_impl(const execution_pipeline::Timeline& timeline, const Declarations& declared,
                           Positions* positions, Append append_kernel) {
  Output schedule;
  std::vector<std::pair<size_t, const Kernels*>> pending;
  const auto append = [&](const Kernels& kernels) { for (const auto& kernel : kernels) append_kernel(schedule, kernel); };
  const auto drain = [&] {
    for (const auto& [node, kernels] : pending) {
      if (positions) positions->producers.at(node).deferred = schedule.size();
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
        const auto before_claims = schedule.size();
        append(optimizer->second.before_claims);
        drain();
        if (positions) positions->optimizers[node->node] = {before_claims, schedule.size()};
        append(optimizer->second.update);
      }
      if (const auto producer = declared.producers.find(node->node); producer != declared.producers.end()) {
        if (positions) positions->producers[node->node] = {schedule.size(),0};
        append(producer->second.registration);
        pending.emplace_back(node->node, &producer->second.deferred);
      }
    } else {
      drain();
    }
  }
  // A later reader still runs this work. Absence from a batch does not remove it.
  drain();
  return schedule;
}
inline Kernels compose(const execution_pipeline::Timeline& timeline, const Declarations& declared,
                       Positions* positions = nullptr) {
  return compose_impl<Kernels>(timeline, declared, positions,
      [](Kernels& out, const auto& kernel) { out.push_back(kernel); });
}
using KernelReferences = std::vector<const program_stream::ScheduledKernel*>;
inline KernelReferences compose_references(const execution_pipeline::Timeline& timeline, const Declarations& declared,
                                           Positions* positions = nullptr) {
  return compose_impl<KernelReferences>(timeline, declared, positions,
      [](KernelReferences& out, const auto& kernel) { out.push_back(&kernel); });
}
struct SelectionRuns {
  std::vector<program_partition::Requirement> requirements;
  std::vector<size_t> lengths;
  size_t fingerprint = 0;
};
// Whole-step selection permits every cut. The DP transition for an identical
// requirement is idempotent after one allowed interior cut: another switch
// cannot improve its score, and equal scores stay with the current program.
// Retain the first two entries so the initial cyclic state can switch inside
// its run; never apply this reduction to schedules with forbidden cuts.
inline SelectionRuns selection_runs(const KernelReferences& kernels) {
  SelectionRuns result;
  const auto same = [](const auto& a, const auto& b) {
    return a.profile == b.profile && a.capabilities == b.capabilities;
  };
  for (size_t i = 0; i < kernels.size();) {
    size_t end = i + 1;
    auto needs = kernels[i]->needs;
    while (end < kernels.size() && kernels[end]->keep_with_previous) {
      const auto& next = kernels[end++]->needs;
      if (needs.profile != next.profile) throw std::invalid_argument("incompatible co-resident kernels");
      needs.capabilities.insert(next.capabilities.begin(), next.capabilities.end());
    }
    const bool grouped = end - i > 1;
    if (!grouped)
      while (end < kernels.size() && !kernels[end]->keep_with_previous &&
             (end+1 == kernels.size() || !kernels[end+1]->keep_with_previous) &&
             same(needs, kernels[end]->needs)) ++end;
    result.requirements.push_back(needs);
    result.lengths.push_back(grouped ? end - i : 1);
    if (!grouped && end - i > 1) {
      result.requirements.push_back(needs);
      result.lengths.push_back(end - i - 1);
    }
    const auto mix = [&](size_t value) {
      result.fingerprint ^= value + size_t(0x9e3779b9) + (result.fingerprint << 6) + (result.fingerprint >> 2);
    };
    mix(std::hash<std::string>{}(needs.profile));
    for (const auto& cap : needs.capabilities) mix(std::hash<std::string>{}(cap));
    mix(grouped);
    mix(end - i);
    i = end;
  }
  return result;
}
}  // namespace step_schedule
