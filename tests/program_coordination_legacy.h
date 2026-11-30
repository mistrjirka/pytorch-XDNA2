#pragma once

#include <optional>

#include "program_outcome.h"
#include "program_stream.h"

namespace legacy_program_partition {
using namespace program_partition;
inline Result choose_programs_old(const std::vector<Stage>& stages, const std::vector<Candidate>& candidates) {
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
  std::vector<std::vector<bool>> allowed(n, std::vector<bool>(m));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j)
      allowed[i][j] = !std::holds_alternative<Rejected>(candidates[j].outcome) && covers(candidates[j], stages[i]);

  for (size_t first = 0; first < m; ++first) {
    if (!allowed[0][first]) continue;
    std::vector<Score> previous(m, unreachable);
    previous[first] = {0, size_t(std::holds_alternative<Unbuilt>(candidates[first].outcome))};
    std::vector<std::vector<size_t>> parent(n, std::vector<size_t>(m, m));
    for (size_t i = 1; i < n; ++i) {
      auto best = std::min_element(previous.begin(), previous.end());
      const size_t best_index = size_t(best - previous.begin());
      std::vector<Score> next(m, unreachable);
      for (size_t j = 0; j < m; ++j) {
        if (!allowed[i][j]) continue;
        next[j] = previous[j];
        parent[i][j] = j;
        if (stages[i].cut_before && *best != unreachable) {
          Score switched{best->first + 1, best->second + size_t(std::holds_alternative<Unbuilt>(candidates[j].outcome))};
          if (switched < next[j]) {
            next[j] = switched;
            parent[i][j] = best_index;
          }
        }
      }
      previous = std::move(next);
    }
    for (size_t last = 0; last < m; ++last) {
      if (previous[last] == unreachable || (last != first && !stages[0].cut_before)) continue;
      Score score = previous[last];
      score.first += size_t(last != first);
      if (score >= optimum) continue;
      optimum = score;
      assignment.resize(n);
      assignment.back() = last;
      for (size_t i = n - 1; i; --i) assignment[i - 1] = parent[i][assignment[i]];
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
}

namespace legacy_program_coordination {
namespace pp = program_partition;
using Outcome = decltype(pp::Candidate{}.outcome);
using Facts = std::map<std::string, Outcome>;  // canonical request -> checked compiler outcome

struct Request {
  pp::Requirement needs;
  size_t seed;  // First covered requirement, also the real stream index in the stream API.
};
struct Proposals {
  std::vector<pp::Stage> stages;
  std::map<std::string, Request> requests;
};
struct Choice {
  std::vector<pp::Candidate> candidates;
  pp::Result result;
};
struct Cached {
  std::filesystem::path directory;
  program_outcome::Outcome outcome;
};

inline Proposals propose_requirements(const std::vector<pp::Requirement>& requirements,
                                      const program_stream::Catalogue& catalogue, const std::vector<bool>& cuts = {}) {
  catalogue.validate();
  if (!cuts.empty() && cuts.size() != requirements.size()) throw std::invalid_argument("requirement cut count differs from schedule");
  Proposals result;
  const size_t n = requirements.size();
  for (size_t i = 0; i < n; ++i) {
    auto needs = requirements[i];
    result.requests.emplace(catalogue.request_json(needs), Request{needs, i});
    result.stages.push_back({std::move(needs), cuts.empty() || cuts[i]});
  }
  // Propose only the unions choose() can ask about: each stage, and every
  // cyclic run of whole blocks (stages joined by forbidden cuts), which
  // includes the whole union. Unions of built images that serve
  // non-adjacent submissions are added on demand by coordinate().
  // The former closure of all requirement unions grew as 2^requirements and
  // never finished planning lab04 (many distinct export/layout fragments).
  struct Block { pp::Requirement needs; size_t first; };
  std::vector<Block> blocks;
  for (size_t start = 0; start < n; ++start) {
    if (!result.stages[start].cut_before) continue;
    Block block{result.stages[start].needs, start};
    bool one_profile = true;
    for (size_t next = (start + 1) % n; !result.stages[next].cut_before; next = (next + 1) % n) {
      one_profile = one_profile && result.stages[next].needs.profile == block.needs.profile;
      block.needs.capabilities.insert(result.stages[next].needs.capabilities.begin(), result.stages[next].needs.capabilities.end());
    }
    if (one_profile) blocks.push_back(std::move(block));  // A mixed block is infeasible, choose() reports it.
  }
  std::set<std::pair<std::string, std::set<std::string>>> seen;
  if (n) {  // The whole union, also when no stage allows a cut.
    auto whole = result.stages[0].needs;
    bool one_profile = true;
    for (const auto& stage : result.stages) {
      one_profile = one_profile && stage.needs.profile == whole.profile;
      whole.capabilities.insert(stage.needs.capabilities.begin(), stage.needs.capabilities.end());
    }
    if (one_profile && seen.insert({whole.profile, whole.capabilities}).second)
      result.requests.emplace(catalogue.request_json(whole), Request{whole, 0});
  }
  // Walk the doubled ring backwards, retaining only the shortest prefix
  // for each distinct union. Extending an unchanged union cannot create a
  // new proposal, even after prepending another block. This avoids scanning
  // every pair of positions in long schedules of small repeated stages.
  struct Prefix { size_t length; std::set<std::string> capabilities; };
  const auto count = blocks.size();
  std::vector<std::vector<Prefix>> prefixes(count);
  std::vector<Prefix> wrap;
  for (size_t i = 2 * count; i-- > 0;) {
    const auto& needs = blocks[i % count].needs;
    const auto& next = i + 1 < count ? prefixes[i + 1] : wrap;
    std::vector<Prefix> current{{1, needs.capabilities}};
    if (needs.profile == blocks[(i + 1) % count].needs.profile) {
      for (const auto& prefix : next) {
        if (prefix.length >= count) break;
        auto combined = prefix.capabilities;
        combined.insert(needs.capabilities.begin(), needs.capabilities.end());
        if (combined != current.back().capabilities)
          current.push_back({prefix.length + 1, std::move(combined)});
      }
    }
    if (i < count) prefixes[i] = std::move(current);
    else wrap = std::move(current);
  }
  for (size_t start = 0; start < count; ++start) {
    for (const auto& prefix : prefixes[start]) {
      pp::Requirement run{blocks[start].needs.profile, prefix.capabilities};
      if (!seen.insert({run.profile, run.capabilities}).second) continue;
      result.requests.emplace(catalogue.request_json(run), Request{run, blocks[start].first});
    }
  }
  return result;
}

inline Proposals propose(const program_stream::StreamList& streams, const program_stream::Catalogue& catalogue,
                         const std::vector<bool>& cuts = {}) {
  catalogue.validate();
  std::vector<pp::Requirement> requirements;
  for (const auto& stream : streams) {
    if (stream.key.empty() || stream.compiler_arguments().empty())
      throw std::invalid_argument("a lowered stream needs its compiler key and arguments");
    requirements.push_back(catalogue.select(stream).needs);
  }
  return propose_requirements(requirements, catalogue, cuts);
}

// The proposal closure holds every union of stage requirements, so it grows
// as 2^fragments. Code, core data and memory-tile data only grow when
// capabilities are added (more kernels, buffers and call chains), so an
// unbuilt superset of a rejected union is rejected with the subset's
// evidence. TODO: if a kernel ever shrinks with more fragments, this may add
// a switch, never a wrong program. Revisit if a built superset contradicts it.
inline std::optional<pp::Rejected> rejected_subset(const pp::Candidate& candidate,
                                                   const std::vector<pp::Candidate>& known) {
  for (const auto& other : known) {
    const auto* rejected = std::get_if<pp::Rejected>(&other.outcome);
    if (rejected && other.provides.profile == candidate.provides.profile &&
        std::includes(candidate.provides.capabilities.begin(), candidate.provides.capabilities.end(),
                      other.provides.capabilities.begin(), other.provides.capabilities.end()))
      return *rejected;
  }
  return std::nullopt;
}

inline Choice choose(const Proposals& proposals, const Facts& facts) {
  std::vector<pp::Candidate> all, candidates;
  for (const auto& [identity, request] : proposals.requests) {
    auto found = facts.find(identity);
    all.push_back({identity, request.needs, found == facts.end() ? Outcome{pp::Unbuilt{}} : found->second});
  }
  std::vector<std::set<size_t>> coverage;
  for (auto& candidate : all) {
    std::set<size_t> covered;
    for (size_t i = 0; i < proposals.stages.size(); ++i)
      if (pp::covers(candidate, proposals.stages[i])) covered.insert(i);
    if (std::holds_alternative<pp::Unbuilt>(candidate.outcome))
      if (auto rejected = rejected_subset(candidate, all)) candidate.outcome = *rejected;
    candidates.push_back(candidate);
    coverage.push_back(std::move(covered));
  }
  auto subset = [&](size_t left, size_t right) {
    return std::includes(coverage[right].begin(), coverage[right].end(), coverage[left].begin(), coverage[left].end());
  };
  auto dominated = [&](size_t index, bool verified) {
    for (size_t other = 0; other < candidates.size(); ++other) {
      if (verified ? !std::holds_alternative<pp::Verified>(candidates[other].outcome)
                   : !std::holds_alternative<pp::Unbuilt>(candidates[other].outcome)) continue;
      if (subset(index, other) && (coverage[index] != coverage[other] || candidates[other].identity < candidates[index].identity))
        return true;
    }
    return false;
  };
  std::vector<pp::Candidate> frontier;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (std::holds_alternative<pp::Rejected>(candidates[i].outcome)) {
      frontier.push_back(candidates[i]);  // Keep exact-union boundary evidence.
    } else if (std::holds_alternative<pp::Verified>(candidates[i].outcome)) {
      if (!dominated(i, true)) frontier.push_back(candidates[i]);
    } else if (!dominated(i, false)) {
      bool known = false;
      for (size_t j = 0; j < candidates.size(); ++j)
        if (std::holds_alternative<pp::Verified>(candidates[j].outcome) && subset(i, j)) known = true;
      if (!known) frontier.push_back(candidates[i]);
    }
  }
  // Which unions to compile. Optimistic top-down search compiled the largest
  // unbuilt unions first and walked the whole lattice when they all overflowed
  // (147 images for lab04's head). Instead:
  // 1. The whole union first: one build when everything fits.
  // 2. Else greedy maximal runs from every allowed cut, cyclically. A run
  //    grows while its union is verified (or inside a verified union) and is
  //    cut where it is rejected (or holds a rejected union). With monotone
  //    feasibility, greedy runs need the fewest programs on a line. The first
  //    unknown union of each chain is compiled, all chains in parallel.
  // 3. Then the switch DP over built images only. Its split proofs are the
  //    rejected unions the probes found, or one more build each.
  using Key = std::pair<std::string, std::set<std::string>>;
  std::map<Key, size_t> by_needs;
  for (size_t i = 0; i < candidates.size(); ++i)
    by_needs.emplace(Key{candidates[i].provides.profile, candidates[i].provides.capabilities}, i);
  enum class Fit { Yes, No, Unknown };
  auto fit = [&](const pp::Requirement& needs, std::set<size_t>& probes) {
    const pp::Candidate probe{"", needs, pp::Unbuilt{}};
    const auto found = by_needs.find(Key{needs.profile, needs.capabilities});
    if (found != by_needs.end()) {
      const auto& outcome = candidates[found->second].outcome;
      if (std::holds_alternative<pp::Verified>(outcome)) return Fit::Yes;
      if (std::holds_alternative<pp::Rejected>(outcome)) return Fit::No;
    } else if (rejected_subset(probe, candidates)) {
      return Fit::No;
    }
    for (const auto& c : candidates)
      if (std::holds_alternative<pp::Verified>(c.outcome) && c.provides.profile == needs.profile &&
          std::includes(c.provides.capabilities.begin(), c.provides.capabilities.end(),
                        needs.capabilities.begin(), needs.capabilities.end()))
        return Fit::Yes;
    if (found == by_needs.end()) throw std::logic_error("a union of stage requirements is missing from the proposals");
    probes.insert(found->second);
    return Fit::Unknown;
  };
  const auto& stages = proposals.stages;
  const size_t n = stages.size();
  std::vector<pp::Candidate> built;
  for (const auto& candidate : frontier)
    if (!std::holds_alternative<pp::Unbuilt>(candidate.outcome)) built.push_back(candidate);
  std::set<size_t> probes;
  auto needs_build = [&] { return Choice{candidates, pp::NeedsBuild{{probes.begin(), probes.end()}}}; };
  // The switch DP over built images. A split needs its exact union's facts:
  // compile proposed unions, and let the caller propose unions it lacks.
  auto over_built = [&]() -> Choice {
    auto result = legacy_program_partition::choose_programs_old(stages, built);
    auto* missing = std::get_if<pp::NeedsComposition>(&result);
    if (!missing) return {built, std::move(result)};
    bool absent = false;
    for (const auto& [left, right] : missing->programs) {
      auto needs = built[left].provides;
      needs.capabilities.insert(built[right].provides.capabilities.begin(), built[right].provides.capabilities.end());
      const auto found = by_needs.find(Key{needs.profile, needs.capabilities});
      if (found == by_needs.end()) absent = true;
      else if (std::holds_alternative<pp::Unbuilt>(candidates[found->second].outcome)) probes.insert(found->second);
    }
    if (!probes.empty()) return needs_build();
    if (absent) return {built, std::move(result)};
    // A coverage-equivalent proposal may carry different engine capabilities.
    // Retry with all exact unions rather than invent a family boundary.
    return {candidates, legacy_program_partition::choose_programs_old(stages, candidates)};
  };
  if (!n) return over_built();
  pp::Requirement whole = stages[0].needs;
  bool one_profile = true;
  for (const auto& stage : stages) {
    one_profile = one_profile && stage.needs.profile == whole.profile;
    whole.capabilities.insert(stage.needs.capabilities.begin(), stage.needs.capabilities.end());
  }
  const auto whole_fit = one_profile ? fit(whole, probes) : Fit::No;
  if (whole_fit == Fit::Unknown) return needs_build();
  if (whole_fit == Fit::Yes) return over_built();
  // No single image: a cyclic plan needs at least two switches. Built images
  // that reach that bound end the search.
  {
    auto best = over_built();
    const auto* ready = std::get_if<pp::Ready>(&best.result);
    if (std::holds_alternative<pp::NeedsBuild>(best.result) || (ready && ready->switches.size() <= 2)) return best;
    probes.clear();
  }
  // Stages joined by a forbidden cut form one block. A rejected block makes
  // every plan infeasible; greedy runs grow block by block.
  std::vector<pp::Requirement> blocks;
  for (size_t start = 0; start < n; ++start) {
    if (!stages[start].cut_before) continue;
    auto block = stages[start].needs;
    for (size_t next = (start + 1) % n; !stages[next].cut_before; next = (next + 1) % n) {
      if (stages[next].needs.profile != block.profile) return {candidates, pp::Infeasible{}};
      block.capabilities.insert(stages[next].needs.capabilities.begin(), stages[next].needs.capabilities.end());
    }
    if (fit(block, probes) == Fit::No) return {candidates, pp::Infeasible{}};
    blocks.push_back(std::move(block));
  }
  if (!probes.empty()) return needs_build();
  // Greedy continuation is determined by the next block and the current
  // union. Cache the distance to its first unknown fit, independently of
  // the starting cut. A repeated state is a cycle with no unknown fit.
  struct Continuation { size_t distance; size_t probe; };
  const size_t count = blocks.size();
  std::vector<std::map<Key, Continuation>> continuations(count);
  std::vector<Continuation*> path;
  for (size_t start = 0; start < count; ++start) {
    auto run = blocks[start];
    size_t next_index = (start + 1) % count;
    Continuation tail{count, 0};
    path.clear();
    for (;;) {
      auto [where, inserted] = continuations[next_index].try_emplace(
          Key{run.profile, run.capabilities}, Continuation{count, 0});
      if (!inserted) {
        tail = where->second;
        break;
      }
      path.push_back(&where->second);
      const auto& next = blocks[next_index];
      auto merged = run;
      merged.capabilities.insert(next.capabilities.begin(), next.capabilities.end());
      std::set<size_t> first_probe;
      const auto merged_fit = next.profile == run.profile ? fit(merged, first_probe) : Fit::No;
      if (merged_fit == Fit::Unknown) {
        tail = {0, *first_probe.begin()};
        break;
      }
      run = merged_fit == Fit::Yes ? std::move(merged) : next;
      next_index = (next_index + 1) % count;
    }
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      if (tail.distance < count) ++tail.distance;
      **it = tail;
    }
    if (tail.distance < count) probes.insert(tail.probe);
  }
  if (!probes.empty()) return needs_build();
  return over_built();
}

}  // namespace legacy_program_coordination
