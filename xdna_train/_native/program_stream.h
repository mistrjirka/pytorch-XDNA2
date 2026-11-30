#pragma once

#include "program_partition.h"
#include <array>
#include <bitset>
#include <codecvt>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>

namespace program_stream {

// Arguments remain the exact family command line. Selectors are the typed
// fields the catalogue reads, not an inference from the graph stage's kind.
// tanh, sigmoid, clamp and their backwards name the operations a stream's
// tag-7 export packets may request: each requires its compiled fragment, like
// prologue does.
// combine: a sum's per-source operations (conv3x3w combine), the combine engine.
// reduce: a sum's statistics (its own fragment, so images without a mean keep
// their code). The stream option stays stats; stats selects only a conv's.
// divide: a sum's prologue divides by constants (an exact fp32 reciprocal).
inline constexpr std::array<const char*, 33> kWindowFields = {
    "merge", "split", "fold", "unfold", "coef", "phase", "pool", "add", "mat", "maxp", "prologue", "stats", "epilogue",
    "tanh", "sigmoid", "clamp", "tanh_backward", "sigmoid_backward", "clamp_backward", "combine", "reduce", "abs", "sgn",
    "divide", "channel_sum", "log_sigmoid", "channel_layout", "log_sigmoid_backward", "dense", "fold_worker", "sample_stream", "bn_dx", "bn_bias"};
using WindowSelectors = std::array<int64_t, kWindowFields.size()>;
using WindowFeatures = std::bitset<kWindowFields.size()>;
inline WindowFeatures window_features(const WindowSelectors& selectors) {
  WindowFeatures features;
  for (size_t i = 0; i < selectors.size(); ++i) {
    if (selectors[i] < 0) throw std::invalid_argument("invalid window stream selector");
    features.set(i, selectors[i] != 0);
  }
  return features;
}

inline constexpr size_t selector_index(std::string_view field) {
  for (size_t i = 0; i < kWindowFields.size(); ++i)
    if (field == kWindowFields[i]) return i;
  throw std::invalid_argument("unknown window stream selector");
}

struct Stream {
  std::string family, key, arguments;
  // Fixed storage avoids a heap allocation per selector on every replay.
  std::optional<WindowSelectors> selectors;
  // Long repeated recipes can share one owned argument string. Per-use
  // positions/buffer bindings are not shared and remain in schedule order.
  std::shared_ptr<const std::string> shared_arguments;
  const std::string& compiler_arguments() const {
    return shared_arguments ? *shared_arguments : arguments;
  }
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
template <class Recipe>
struct Required {
  Recipe recipe;
  program_partition::Requirement needs;
};
// Match the compiler's canonical JSON encoding, including Unicode registry
// symbols. This encodes requests only. It is not a parser for compiler facts.
inline std::string quote_json(const std::string& value) {
  std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> converter;
  std::string result = "\"";
  auto unit = [&](uint32_t c) {
    constexpr char digits[] = "0123456789abcdef";
    result += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4) result += digits[(c >> shift) & 15];
  };
  for (char32_t c : converter.from_bytes(value)) {
    if (c == '"' || c == '\\') { result += '\\'; result += char(c); }
    else if (c == '\b') result += "\\b";
    else if (c == '\f') result += "\\f";
    else if (c == '\n') result += "\\n";
    else if (c == '\r') result += "\\r";
    else if (c == '\t') result += "\\t";
    else if (c < 32 || c >= 127) {
      if (c >= 0xd800 && c <= 0xdfff) throw std::invalid_argument("invalid UTF-8 catalogue symbol");
      if (c <= 0xffff) unit(c);
      else { c -= 0x10000; unit(0xd800 + (c >> 10)); unit(0xdc00 + (c & 1023)); }
    } else result += char(c);
  }
  return result + '"';
}

struct StreamKeys {
  std::string compiler, submission;
};
struct Catalogue {
  std::string target, profile;
  std::map<std::string, std::string> engine_of;  // stream family -> image engine
  std::map<std::string, StreamKeys> keys;
  std::vector<std::string> image_order, window_order;
  std::set<std::string> fields;
  std::vector<Mode> modes;
  std::vector<std::pair<std::string, std::string>> attachments;
  std::map<std::string, std::set<std::string>> compatible;
  std::map<std::string, int64_t> completion;  // private completion storage every stream writes

  void validate() const {
    if (target.empty() || profile.empty() || engine_of.empty() || fields.empty() || modes.empty() ||
        !modes.back().any.empty())
      throw std::invalid_argument("program stream catalogue needs target, profile, engines and a final default mode");
    if (fields != std::set<std::string>(kWindowFields.begin(), kWindowFields.end()))
      throw std::invalid_argument("window stream selector ABI differs from catalogue");
    if (keys.size() != engine_of.size()) throw std::invalid_argument("missing program stream key contract");
    for (const auto& [family, engine] : engine_of)
      if (!keys.count(family)) throw std::invalid_argument("missing program stream key contract");
    std::set<std::string> image_engines;
    for (const auto& [family, engine] : engine_of) image_engines.insert(engine);
    if (image_order.size() != image_engines.size() ||
        std::set<std::string>(image_order.begin(), image_order.end()) != image_engines)
      throw std::invalid_argument("invalid catalogue image order");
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
    if (window_order.size() != engines.size() || std::set<std::string>(window_order.begin(), window_order.end()) != engines)
      throw std::invalid_argument("invalid catalogue window order");
    for (const auto& [fragment, field] : attachments) {
      if (fragment.empty() || !fields.count(field)) throw std::invalid_argument("unknown window attachment selector");
      used.insert(field);
    }
    if (used != fields) throw std::invalid_argument("unused window stream selector");
    for (const auto& [family, engine] : engine_of)
      if (family.empty() || engine.empty()) throw std::invalid_argument("empty program stream family or engine");
  }

  std::string submission_key(const std::string& family, const std::string& key) const {
    return keys.at(family).submission + key;
  }

  // Compatibility replay names are not compiler filenames. Keep their
  // translation in the catalogue until the generic executor retires them.
  std::string compiler_key(const Stream& stream) const {
    const auto& format = keys.at(stream.family);
    if (stream.key.compare(0, format.submission.size(), format.submission) != 0 ||
        stream.key.size() == format.submission.size())
      throw std::invalid_argument("stream key differs from catalogue submission format");
    return format.compiler + stream.key.substr(format.submission.size());
  }

  std::string request_json(const program_partition::Requirement& needs) const {
    if (needs.profile != target + "/" + profile || needs.capabilities.empty())
      throw std::invalid_argument("program request profile or capabilities differ from catalogue");
    auto remaining = needs.capabilities;
    std::string engines;
    for (const auto& image : image_order) {
      std::string entry;
      if (image == "window") {
        std::string selected, fragments;
        std::set<std::string> supported;
        for (const auto& name : window_order) {
          if (!remaining.erase("window/engine/" + name)) continue;
          selected += (selected.empty() ? "" : ",") + quote_json(name);
          supported.insert(compatible.at(name).begin(), compatible.at(name).end());
        }
        for (const auto& [name, field] : attachments) {
          if (!remaining.erase("window/fragment/" + name)) continue;
          if (!supported.count(name)) throw std::invalid_argument("program has no compatible attachment for " + name);
          fragments += (fragments.empty() ? "" : ",") + quote_json(name);
        }
        if (!selected.empty())
          entry = "{\"engine\":\"window\",\"engines\":[" + selected + "],\"fragments\":[" + fragments + "]}";
      } else if (remaining.erase(image)) {
        entry = "{\"engine\":" + quote_json(image);
        std::string fragments;
        for (const auto* name : {"fitted", "indexed", "bf16", "bf16_map", "blocked", "blocked_map", "edge", "float", "map", "norm", "stats", "relu", "cast", "rows", "sweeps", "frame", "add", "threshold", "bias", "pack"})
          if (remaining.erase(image + "/fragment/" + name))
            fragments += (fragments.empty() ? "" : ",") + quote_json(name);
        if (!fragments.empty()) entry += ",\"fragments\":[" + fragments + "]";
        entry += "}";
      }
      if (!entry.empty()) engines += (engines.empty() ? "" : ",") + entry;
    }
    if (!remaining.empty() || engines.empty()) throw std::invalid_argument("unknown program request capability");
    return "{\"engines\":[" + engines + "],\"profile\":" + quote_json(profile) + ",\"schema\":1,\"target\":" + quote_json(target) + "}";
  }

private:
  template <class Fields>
  Selection select_fields(const std::string& family, const std::optional<Fields>& selectors) const {
    static_assert(std::is_same_v<Fields, WindowSelectors> || std::is_same_v<Fields, WindowFeatures>);
    auto found = engine_of.find(family);
    if (found == engine_of.end()) throw std::invalid_argument("unknown program stream family: " + family);
    Selection result{found->second, {}, {}, {target + "/" + profile, {}}};
    if (result.image_engine != "window") {
      if (selectors) throw std::invalid_argument("non-window stream has window selectors");
      result.needs.capabilities.insert(result.image_engine);
      if(result.image_engine=="float_loss")result.needs.capabilities.insert("float_loss/fragment/frame");
      if(result.image_engine=="parameter_pack")result.needs.capabilities.insert("parameter_pack/fragment/pack");
      return result;
    }
    if (!selectors) throw std::invalid_argument("window stream needs every selector");
    const WindowFeatures features = [&] {
      if constexpr (std::is_same_v<Fields, WindowSelectors>) return window_features(*selectors);
      else return *selectors;
    }();
    auto value = [&](const std::string& field) { return features.test(selector_index(field)); };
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
public:
  Selection select_features(const std::string& family, const std::optional<WindowFeatures>& features) const {
    return select_fields(family, features);
  }
  Selection select(const std::string& family, const std::optional<WindowSelectors>& selectors) const {
    return select_fields(family, selectors);
  }
  Selection select_handler(const std::string& family,const std::string& fragment) const {
    auto result=select(family,std::nullopt);
    if(result.image_engine=="float_loss")result.needs.capabilities.erase("float_loss/fragment/frame");
    if(result.image_engine=="parameter_pack")result.needs.capabilities.erase("parameter_pack/fragment/pack");
    result.needs.capabilities.insert(result.image_engine+"/fragment/"+fragment);
    return result;
  }
  Selection select(const Stream& stream) const {
    if(stream.family=="float_loss" || stream.family=="float_reduce" || stream.family=="float_ce_log" || stream.family=="float_ce_nll")
      if(stream.selectors)throw std::invalid_argument("row handler stream has window selectors");
    if(stream.family=="float_loss") {
      const auto args=stream.compiler_arguments();
      for (const auto& [option, fragment] : {std::pair{"--tasks ","frame"},
           {"--bf16-add ","add"}, {"--bf16-threshold-backward ","threshold"},
           {"--bf16-column-sum ","bias"}})
        if (args.find(option)==0) return select_handler(stream.family,fragment);
      throw std::invalid_argument("unknown production FloatLoss handler");
    }
    if(stream.family=="parameter_pack" && stream.compiler_arguments().find("--bias-values ")==0 &&
       stream.compiler_arguments().find(" --bias-all 1")!=std::string::npos)
      return select_handler(stream.family,"bias");
    if(stream.family=="float_ce_log")return select_handler(stream.family,stream.compiler_arguments().find("--log-softmax-sweeps ")==0?"sweeps":"rows");
    if(stream.family=="float_ce_nll")return select_handler(stream.family,stream.compiler_arguments().find("--nll-indexed ")==0?"indexed":"fitted");
    if(stream.family=="float_reduce") {
      const auto key=compiler_key(stream);
      if(key.find("float_reduce_sigmoid_")==0)return select_handler(stream.family,"relu");
      if(key.find("float_reduce_cast_")==0)return select_handler(stream.family,"cast");
      if(key.find("float_reduce_stats_")==0)return select_handler(stream.family,"stats");
      if(key.find("float_reduce_reduce_blocked_")==0) {
        // Rows::key ends with the output block stride and the reverse flag.
        const auto end=key.rfind('_'), start=key.rfind('_',end-1);
        return select_handler(stream.family,key.substr(start+1,end-start-1)=="0"?"blocked":"blocked_map");
      }
      if(key.find("float_reduce_reduce_odd_planar_")==0)return select_handler(stream.family,"edge");
      if(key.find("float_reduce_reduce_rows_")==0)
        return select_handler(stream.family,key.find("_d")!=std::string::npos || key.find("_planar")!=std::string::npos?"bf16_map":"bf16");
      if(key.find("float_reduce_reduce_n")!=0)throw std::invalid_argument("unknown FloatReduce key");
      const auto start=key.find("_m");
      if(start==std::string::npos)throw std::invalid_argument("missing FloatReduce mode");
      const auto mode=std::stoi(key.substr(start+2));
      return select_handler(stream.family,mode==3 || mode==4?"norm":mode==5?"bf16":mode==16?"relu":mode>=6?"map":"float");
    }
    return select(stream.family, stream.selectors);
  }

};
// One declared kernel in execution order. Some movers exist only for a physical
// source format known at execution: they stay declared, with a late run count.
struct ScheduledKernel {
  program_partition::Requirement needs;
  bool optional_runs = false;  // zero or more runs, adjacent to their consumer
  // A capability can cover distinct stages (e.g. Adam ingress and pack).
  // This disambiguates their lowering without constraining image selection.
  std::string submission_prefix;
  bool keep_with_previous = false;  // verified co-resident parts of one submission
  ScheduledKernel(program_partition::Requirement required, bool optional = false, std::string prefix = {},
                  bool co_resident = false)
      : needs(std::move(required)), optional_runs(optional), submission_prefix(std::move(prefix)),
        keep_with_previous(co_resident) {}
};

// The declared kernel each lowered stream implements. Rejects any mismatch.
inline std::vector<size_t> align_schedule(const std::vector<ScheduledKernel>& declared,
                                          const StreamList& streams, const Catalogue& catalogue) {
  const auto matches = [&](const ScheduledKernel& kernel, const Stream& stream) {
    if (stream.key.compare(0, kernel.submission_prefix.size(), kernel.submission_prefix) != 0) return false;
    const auto actual = catalogue.select(stream).needs;
    return kernel.needs.profile == actual.profile && kernel.needs.capabilities == actual.capabilities;
  };
  std::vector<size_t> assigned;
  assigned.reserve(streams.size());
  for (size_t i = 0; i < declared.size(); ++i) {
    if (declared[i].optional_runs) {
      while (assigned.size() < streams.size() && matches(declared[i], streams[assigned.size()])) assigned.push_back(i);
      continue;
    }
    if (assigned.size() == streams.size()) throw std::invalid_argument("lowered stream count differs from declared program schedule");
    if (!matches(declared[i], streams[assigned.size()])) throw std::invalid_argument("lowered kernels differ from declared program stage " + std::to_string(i));
    assigned.push_back(i);
  }
  if (assigned.size() != streams.size()) throw std::invalid_argument("lowered stream count differs from declared program schedule");
  return assigned;
}
inline void validate_schedule(const std::vector<ScheduledKernel>& declared,
                              const StreamList& streams, const Catalogue& catalogue) {
  align_schedule(declared, streams, catalogue);
}

inline Catalogue& catalogue() {
  static auto* value = new Catalogue();  // set once, before graph execution
  return *value;
}

}  // namespace program_stream
