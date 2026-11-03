#pragma once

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

inline Choice choose(const Proposals& proposals, const Facts& facts) {
  std::vector<pp::Candidate> candidates;
  std::vector<std::set<size_t>> coverage;
  for (const auto& [identity, request] : proposals.requests) {
    auto found = facts.find(identity);
    candidates.push_back({identity, request.needs, found == facts.end() ? Outcome{pp::Unbuilt{}} : found->second});
    std::set<size_t> covered;
    for (size_t i = 0; i < proposals.stages.size(); ++i)
      if (pp::covers(candidates.back(), proposals.stages[i])) covered.insert(i);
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
  auto result = pp::choose_programs(proposals.stages, frontier);
  if (std::holds_alternative<pp::NeedsComposition>(result)) {
    // A coverage-equivalent proposal may carry different engine capabilities.
    // Retry with all exact unions rather than invent a family boundary.
    result = pp::choose_programs(proposals.stages, candidates);
    return {std::move(candidates), std::move(result)};
  }
  return {std::move(frontier), std::move(result)};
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
