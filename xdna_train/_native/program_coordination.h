#pragma once

#include <optional>

#include "program_outcome.h"
#include "program_stream.h"

namespace program_coordination {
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
  std::map<std::string, Request> primitives;
  for (size_t i = 0; i < requirements.size(); ++i) {
    auto needs = requirements[i];
    const auto canonical = catalogue.request_json(needs);
    result.stages.push_back({needs, cuts.empty() || cuts[i]});
    primitives.emplace(canonical, Request{std::move(needs), i});
  }
  // Engine requirements, not layer count or shapes, bound the closure. A
  // verified image can serve non-adjacent submissions across a host flush.
  for (const auto& [identity, primitive] : primitives) {
    std::vector<Request> additions{primitive};
    for (const auto& [other, request] : result.requests) {
      auto combined = request;
      combined.needs.capabilities.insert(primitive.needs.capabilities.begin(), primitive.needs.capabilities.end());
      additions.push_back(std::move(combined));
    }
    for (auto& request : additions) {
      const auto key = catalogue.request_json(request.needs);
      result.requests.emplace(key, std::move(request));
    }
  }
  return result;
}

inline Proposals propose(const program_stream::StreamList& streams, const program_stream::Catalogue& catalogue,
                         const std::vector<bool>& cuts = {}) {
  catalogue.validate();
  std::vector<pp::Requirement> requirements;
  for (const auto& stream : streams) {
    if (stream.key.empty() || stream.arguments.empty())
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
    auto result = pp::choose_programs(stages, built);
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
    return {candidates, pp::choose_programs(stages, candidates)};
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
  for (size_t start = 0; start < blocks.size(); ++start) {
    auto run = blocks[start];
    for (size_t step = 1; step < blocks.size(); ++step) {
      const auto& next = blocks[(start + step) % blocks.size()];
      auto merged = run;
      merged.capabilities.insert(next.capabilities.begin(), next.capabilities.end());
      const auto merged_fit = next.profile == run.profile ? fit(merged, probes) : Fit::No;
      if (merged_fit == Fit::Unknown) break;
      run = merged_fit == Fit::Yes ? std::move(merged) : next;
    }
  }
  if (!probes.empty()) return needs_build();
  return over_built();
}

inline std::map<std::string, Cached> load_cache(const std::filesystem::path& root, const std::string& source,
                                               const program_stream::Catalogue& catalogue, Proposals& proposals) {
  if (!program_outcome::identity(source)) throw std::invalid_argument("invalid program cache source identity");
  std::map<std::string, Cached> result;
  const auto directory = root / source;
  if (proposals.stages.empty() || !std::filesystem::exists(directory)) return result;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const auto request_id = entry.path().filename().string();
    if (!entry.is_directory() || !program_outcome::identity(request_id)) continue;
    const auto file = entry.path() / "program.outcome";
    if (!std::filesystem::exists(file)) continue;
    const auto header = program_outcome::inspect_request(file, source, request_id);
    pp::Requirement needs{catalogue.target + "/" + catalogue.profile, header.capabilities};
    const auto canonical = catalogue.request_json(needs);
    if (canonical != header.canonical_request) throw std::invalid_argument("compiler capabilities differ from canonical request");
    const pp::Candidate candidate{canonical, needs, pp::Unbuilt{}};
    size_t seed = 0;
    while (seed < proposals.stages.size() && !pp::covers(candidate, proposals.stages[seed])) ++seed;
    if (seed == proposals.stages.size()) continue;
    auto checked = program_outcome::read(file, source, request_id, canonical);
    if (!checked) continue;  // A removed result is pending, not a split.
    if (!result.emplace(canonical, Cached{entry.path(), std::move(*checked)}).second)
      throw std::invalid_argument("duplicate compiler result for one canonical program request");
    // A known compatible image may contain engines this graph does not need.
    // Reuse it at equal switch cost rather than rebuilding a smaller image.
    proposals.requests.emplace(canonical, Request{std::move(needs), seed});
  }
  return result;
}

struct Build {
  std::string request;
  size_t seed;
};
struct Plan {
  Proposals proposals;
  Choice choice;
  std::map<std::string, Cached> cached;
  std::vector<Build> builds;
};

inline Plan coordinate(Proposals proposals, const program_stream::Catalogue& catalogue,
                       const std::filesystem::path& root, const std::string& source) {
  auto cached = load_cache(root, source, catalogue, proposals);
  Facts facts;
  for (const auto& [canonical, entry] : cached) {
    if (auto* conflict = std::get_if<pp::Rejected>(&entry.outcome.result)) facts.emplace(canonical, *conflict);
    else facts.emplace(canonical, pp::Verified{});
  }
  auto choice = choose(proposals, facts);
  while (auto* missing = std::get_if<pp::NeedsComposition>(&choice.result)) {
    bool added = false;
    for (const auto& [left, right] : missing->programs) {
      auto combined = proposals.requests.at(choice.candidates[left].identity);
      const auto& other = choice.candidates[right].provides;
      if (combined.needs.profile != other.profile) throw std::invalid_argument("incompatible program composition profiles");
      combined.needs.capabilities.insert(other.capabilities.begin(), other.capabilities.end());
      const auto canonical = catalogue.request_json(combined.needs);
      added = proposals.requests.emplace(canonical, std::move(combined)).second || added;
    }
    if (!added) throw std::logic_error("native coordinator requested an existing composition");
    choice = choose(proposals, facts);
  }
  std::vector<Build> builds;
  if (auto* pending = std::get_if<pp::NeedsBuild>(&choice.result))
    for (const auto i : pending->programs) {
      const auto& canonical = choice.candidates[i].identity;
      builds.push_back({canonical, proposals.requests.at(canonical).seed});
    }
  return {std::move(proposals), std::move(choice), std::move(cached), std::move(builds)};
}

inline Plan coordinate(const program_stream::StreamList& streams, const program_stream::Catalogue& catalogue,
                       const std::filesystem::path& root, const std::string& source, const std::vector<bool>& cuts = {}) {
  return coordinate(propose(streams, catalogue, cuts), catalogue, root, source);
}
inline Plan coordinate_requirements(const std::vector<pp::Requirement>& requirements, const program_stream::Catalogue& catalogue,
                                    const std::filesystem::path& root, const std::string& source,
                                    const std::vector<bool>& cuts = {}) {
  return coordinate(propose_requirements(requirements, catalogue, cuts), catalogue, root, source);
}

}  // namespace program_coordination
