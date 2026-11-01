#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <variant>
#include <vector>

namespace stage_reads {
struct Argument { int argument; };
struct Linked { int argument; size_t link; };
using Rule = std::variant<Argument, Linked>;
inline std::vector<int> external_arguments(const std::vector<Rule>& rules, const std::array<int, 2>& links) {
  std::vector<int> arguments;
  for (const auto& rule : rules) {
    const int argument = std::visit([](const auto& value) { return value.argument; }, rule);
    if (argument < 0) throw std::invalid_argument("negative stage read argument");
    if (const auto* linked = std::get_if<Linked>(&rule)) {
      if (linked->link >= links.size()) throw std::invalid_argument("invalid stage read link");
      if (links[linked->link] >= 0) continue;
    }
    arguments.push_back(argument);
  }
  return arguments;
}
}  // namespace stage_reads
