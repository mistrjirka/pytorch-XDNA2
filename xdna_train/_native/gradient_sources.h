#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <stdexcept>
#include <variant>

namespace gradient_source {

// Reader/operand identifies the original tensor, including slices and the
// inputs of prerequisite computations. Keep graph order for execution, while
// catalogue form matching uses a separately sorted key.
struct Read { int reader, operand; };
struct Term {
  std::string kind;
  int reader, operand;
};
struct Sum {
  std::vector<Term> terms;
  std::vector<int> adds;
  // A fallback can read the finished sum instead of executing its leaves.
  std::optional<Read> root;
};
inline std::string form_key(const std::vector<Term>& terms) {
  std::vector<std::string> kinds;
  for (const auto& term : terms) kinds.push_back(term.kind);
  std::sort(kinds.begin(), kinds.end());
  std::string key;
  for (const auto& kind : kinds) key += (key.empty() ? "" : "+") + kind;
  return key;
}

struct Outside {};
struct StageRows {
  int stage;
  int64_t channel;
};
struct Finished {
  int reader, operand;
  std::variant<Outside, StageRows> source;
};

inline Finished finished(int reader, int operand, int stage = -1, int64_t channel = 0) {
  if (reader < 0 || operand < 0 || stage < -1 || channel < 0 || (stage < 0 && channel != 0))
    throw std::invalid_argument("invalid finished gradient source");
  if (stage >= 0) return {reader, operand, StageRows{stage, channel}};
  return {reader, operand, Outside{}};
}

// A producer outside this submission is read through the original tensor
// operand, which already contains its channel slice. Do not apply it twice.
inline Finished localize(Finished term, int stage) {
  if (stage < -1) throw std::invalid_argument("invalid local gradient producer");
  if (auto* rows = std::get_if<StageRows>(&term.source)) {
    if (stage >= 0) rows->stage = stage;
    else term.source = Outside{};
  }
  return term;
}

}  // namespace gradient_source
