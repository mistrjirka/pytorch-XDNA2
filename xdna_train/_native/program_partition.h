#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace program_partition {

struct Requirement {
  std::string profile;
  std::set<std::string> capabilities;
};

struct Stage {
  Requirement needs;
  bool cut_before = true;
};

struct Unbuilt {};
struct Verified {};
enum class Resource { Code, CoreData, MemoryTileData };
inline const char* resource_name(Resource resource) {
  switch (resource) {
    case Resource::Code: return "code";
    case Resource::CoreData: return "core_data";
    case Resource::MemoryTileData: return "memory_tile_data";
  }
  throw std::invalid_argument("unknown program resource");
}
struct Rejected {
  Resource resource;
  int64_t required = 0, capacity = 0;
};
struct Candidate {
  std::string identity;
  Requirement provides;
  std::variant<Unbuilt, Verified, Rejected> outcome;
};

struct Ready {
  std::vector<size_t> programs;
  std::vector<size_t> switches;  // Includes index zero for the steady-step wrap.
  std::vector<Rejected> conflicts;
};
struct NeedsBuild {
  std::vector<size_t> programs;
};
struct NeedsComposition {
  std::vector<std::pair<size_t, size_t>> programs;
};
struct Infeasible {};
using Result = std::variant<Ready, NeedsBuild, NeedsComposition, Infeasible>;

// Intern stage requirements: even an alternating schedule stores only an ID
// and cut bit per position, never a string/set object per position.
struct CompactStages {
  struct View { const Requirement& needs; bool cut_before; };
  std::vector<Requirement> requirements;
  std::vector<size_t> ids;
  std::vector<bool> cuts;
  std::map<std::pair<std::string, std::set<std::string>>, size_t> interned;
  size_t intern(const Requirement& needs) {
    auto [it, inserted] = interned.try_emplace({needs.profile, needs.capabilities}, requirements.size());
    if (inserted) requirements.push_back(needs);
    return it->second;
  }
  void push_back(const Requirement& needs, bool cut) {
    ids.push_back(intern(needs));
    cuts.push_back(cut);
  }
  size_t size() const { return ids.size(); }
  bool empty() const { return ids.empty(); }
  View operator[](size_t i) const { return {requirements[ids[i]], cuts[i]}; }
  struct Iterator {
    const CompactStages* owner;
    size_t index;
    View operator*() const { return (*owner)[index]; }
    Iterator& operator++() { ++index; return *this; }
    bool operator!=(const Iterator& other) const { return index != other.index; }
  };
  Iterator begin() const { return {this, 0}; }
  Iterator end() const { return {this, size()}; }
};

template <class StageLike>
inline bool covers(const Candidate& candidate, const StageLike& stage) {
  return candidate.provides.profile == stage.needs.profile &&
         std::includes(candidate.provides.capabilities.begin(), candidate.provides.capabilities.end(),
                       stage.needs.capabilities.begin(), stage.needs.capabilities.end());
}

// Optimize the complete cyclic schedule, not forward/backward/optimizer parts.
// Unknown candidates are optimistic proposals, never executable programs. If
// the best proposal needs a build, the caller must obtain compiler facts and
// call again. A host flush alone does not force a different program.
template <class Stages>
inline Result choose_programs(const Stages& stages, const std::vector<Candidate>& candidates) {
  const size_t n = stages.size(), m = candidates.size();
  if (!n) return Ready{};
  std::set<std::string> identities;
  for (const auto& c : candidates) {
    if (c.identity.empty() || !identities.insert(c.identity).second || c.provides.profile.empty() ||
        c.provides.capabilities.empty())
      throw std::invalid_argument("program candidates need unique identities and capabilities");
    if (auto* rejected = std::get_if<Rejected>(&c.outcome))
      if (rejected->capacity <= 0 || rejected->required <= rejected->capacity)
        throw std::invalid_argument("a rejected program needs an actual resource overflow");
  }
  for (const auto& s : stages)
    if (s.needs.profile.empty() || s.needs.capabilities.empty())
      throw std::invalid_argument("stages need a profile and capabilities");

  // The second score only breaks equal-switch ties in favor of known images.
  // Do not accept an extra switch merely to avoid compiling a better proposal.
  using Score = std::pair<size_t, size_t>;
  const size_t infinity = std::numeric_limits<size_t>::max() / 4;
  const Score unreachable{infinity, infinity};
  Score optimum = unreachable;
  std::vector<size_t> assignment;
  std::vector<uint8_t> allowed(n * m);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j)
      allowed[i * m + j] = !std::holds_alternative<Rejected>(candidates[j].outcome) && covers(candidates[j], stages[i]);

  std::vector<size_t> parent(n * m, m);
  std::vector<Score> previous(m), next(m);
  for (size_t first = 0; first < m; ++first) {
    if (!allowed[first]) continue;
    std::fill(previous.begin(), previous.end(), unreachable);
    previous[first] = {0, size_t(std::holds_alternative<Unbuilt>(candidates[first].outcome))};
    for (size_t i = 1; i < n; ++i) {
      auto best = std::min_element(previous.begin(), previous.end());
      const size_t best_index = size_t(best - previous.begin());
      std::fill(next.begin(), next.end(), unreachable);
      for (size_t j = 0; j < m; ++j) {
        if (!allowed[i * m + j]) continue;
        next[j] = previous[j];
        parent[i * m + j] = j;
        if (stages[i].cut_before && *best != unreachable) {
          Score switched{best->first + 1, best->second + size_t(std::holds_alternative<Unbuilt>(candidates[j].outcome))};
          if (switched < next[j]) {
            next[j] = switched;
            parent[i * m + j] = best_index;
          }
        }
      }
      previous.swap(next);
    }
    for (size_t last = 0; last < m; ++last) {
      if (previous[last] == unreachable || (last != first && !stages[0].cut_before)) continue;
      Score score = previous[last];
      score.first += size_t(last != first);
      if (score >= optimum) continue;
      optimum = score;
      assignment.resize(n);
      assignment.back() = last;
      for (size_t i = n - 1; i; --i) assignment[i - 1] = parent[i * m + assignment[i]];
    }
  }
  if (assignment.empty()) return Infeasible{};
  std::set<size_t> pending;
  for (auto j : assignment)
    if (std::holds_alternative<Unbuilt>(candidates[j].outcome)) pending.insert(j);
  if (!pending.empty()) return NeedsBuild{{pending.begin(), pending.end()}};
  Ready ready{assignment, {}, {}};
  std::set<std::pair<size_t, size_t>> compositions;
  for (size_t i = 0; i < n; ++i) {
    size_t left = assignment[(i + n - 1) % n], right = assignment[i];
    if (left == right) continue;
    Requirement combined = candidates[left].provides;
    combined.capabilities.insert(candidates[right].provides.capabilities.begin(), candidates[right].provides.capabilities.end());
    const Rejected* proof = nullptr;
    for (size_t j = 0; j < m; ++j) {
      if (combined.profile != candidates[right].provides.profile || candidates[j].provides.profile != combined.profile ||
          candidates[j].provides.capabilities != combined.capabilities) continue;
      if ((proof = std::get_if<Rejected>(&candidates[j].outcome))) break;
      if (std::holds_alternative<Unbuilt>(candidates[j].outcome)) pending.insert(j);
    }
    if (proof) {
      ready.switches.push_back(i);
      ready.conflicts.push_back(*proof);
    } else {
      compositions.insert(std::minmax(left, right));
    }
  }
  // A limited proposal pool is not evidence that two programs cannot merge.
  // Obtain the exact union's resource facts before publishing a boundary.
  if (!pending.empty()) return NeedsBuild{{pending.begin(), pending.end()}};
  if (!compositions.empty()) return NeedsComposition{{compositions.begin(), compositions.end()}};
  return ready;
}
inline Result choose_programs(const std::vector<Stage>& stages, const std::vector<Candidate>& candidates) {
  return choose_programs<std::vector<Stage>>(stages, candidates);
}

}  // namespace program_partition
