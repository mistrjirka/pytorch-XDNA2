#pragma once

#include "program_partition.h"
#include <array>
#include <map>
#include <optional>

namespace program_stream {

// Arguments remain the exact family command line. Selectors are the typed
// fields the catalogue reads, not an inference from the graph stage's kind.
inline constexpr std::array<const char*, 13> kWindowFields = {
    "merge", "split", "fold", "unfold", "coef", "phase", "pool", "add", "mat", "maxp", "prologue", "stats", "epilogue"};
using WindowSelectors = std::array<int64_t, kWindowFields.size()>;
struct Stream {
  std::string family, key, arguments;
  // Fixed storage avoids a heap allocation per selector on every replay.
  std::optional<WindowSelectors> selectors;
};
using StreamList = std::vector<Stream>;

struct Mode {
  std::string engine;
  std::vector<std::string> any;
};
struct Selection {
  std::string image_engine, window_engine;
  std::vector<std::string> fragments;
  program_partition::Requirement needs;
};
struct Catalogue {
  std::string target, profile;
  std::map<std::string, std::string> engine_of;  // stream family -> image engine
  std::set<std::string> fields;
  std::vector<Mode> modes;
  std::vector<std::pair<std::string, std::string>> attachments;
  std::map<std::string, std::set<std::string>> compatible;

  void validate() const {
    if (target.empty() || profile.empty() || engine_of.empty() || fields.empty() || modes.empty() ||
        !modes.back().any.empty())
      throw std::invalid_argument("program stream catalogue needs target, profile, engines and a final default mode");
    if (fields != std::set<std::string>(kWindowFields.begin(), kWindowFields.end()))
      throw std::invalid_argument("window stream selector ABI differs from catalogue");
    std::set<std::string> used, engines;
    for (size_t i = 0; i < modes.size(); ++i) {
      const auto& mode = modes[i];
      if (mode.engine.empty() || !compatible.count(mode.engine) || !engines.insert(mode.engine).second ||
          (mode.any.empty() && i + 1 != modes.size()))
        throw std::invalid_argument("invalid window stream mode");
      for (const auto& field : mode.any) {
        if (!fields.count(field)) throw std::invalid_argument("unknown window stream selector");
        used.insert(field);
      }
    }
    for (const auto& [fragment, field] : attachments) {
      if (fragment.empty() || !fields.count(field)) throw std::invalid_argument("unknown window attachment selector");
      used.insert(field);
    }
    if (used != fields) throw std::invalid_argument("unused window stream selector");
    for (const auto& [family, engine] : engine_of)
      if (family.empty() || engine.empty()) throw std::invalid_argument("empty program stream family or engine");
  }

  Selection select(const Stream& stream) const {
    auto found = engine_of.find(stream.family);
    if (found == engine_of.end()) throw std::invalid_argument("unknown program stream family: " + stream.family);
    Selection result{found->second, {}, {}, {target + "/" + profile, {}}};
    if (result.image_engine != "window") {
      if (stream.selectors) throw std::invalid_argument("non-window stream has window selectors");
      result.needs.capabilities.insert(result.image_engine);
      return result;
    }
    if (!stream.selectors) throw std::invalid_argument("window stream needs every selector");
    if (std::any_of(stream.selectors->begin(), stream.selectors->end(), [](int64_t v) { return v < 0; }))
      throw std::invalid_argument("invalid window stream selector");
    auto value = [&](const std::string& field) {
      auto it = std::find(kWindowFields.begin(), kWindowFields.end(), field);
      if (it == kWindowFields.end()) throw std::invalid_argument("unknown window stream selector");
      return (*stream.selectors)[size_t(it - kWindowFields.begin())];
    };
    for (const auto& mode : modes) {
      if (!mode.any.empty() && !std::any_of(mode.any.begin(), mode.any.end(),
                                           [&](const auto& field) { return value(field) != 0; })) continue;
      result.window_engine = mode.engine;
      break;
    }
    if (result.window_engine.empty()) throw std::invalid_argument("window stream has no mode");
    result.needs.capabilities.insert("window/engine/" + result.window_engine);
    for (const auto& [fragment, field] : attachments) {
      if (!value(field)) continue;
      if (!compatible.at(result.window_engine).count(fragment))
        throw std::invalid_argument("window stream engine has no compatible " + fragment + " attachment");
      result.fragments.push_back(fragment);
      result.needs.capabilities.insert("window/fragment/" + fragment);
    }
    return result;
  }
};
inline Catalogue& catalogue() {
  static auto* value = new Catalogue();  // set once, before graph execution
  return *value;
}

}  // namespace program_stream
