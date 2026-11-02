#pragma once

#include "program_stream.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace dw_stream {
inline constexpr int64_t kMaxChunks = 32, kMaxGroups = 1024;
struct Recipe {
  int64_t groups, wp, chunks, cochunks;
  bool stride2;
  Recipe(int64_t groups, int64_t wp, int64_t chunks, int64_t cochunks, bool stride2)
      : groups(groups), wp(wp), chunks(chunks), cochunks(cochunks), stride2(stride2) {
    if (groups <= 0 || groups > kMaxGroups || wp <= 0 || chunks <= 0 || chunks > kMaxChunks ||
        cochunks <= 0 || cochunks > kMaxChunks || (stride2 && chunks % 4))
      throw std::invalid_argument("dW needs positive geometry and complete phase chunks");
  }
};
struct PackedRows {};
struct DirectRows {
  int64_t stride;
  explicit DirectRows(int64_t stride) : stride(stride) {
    if (stride <= 0) throw std::invalid_argument("direct dW rows need a positive stride");
  }
};
using Input = std::variant<PackedRows, DirectRows>;
struct Inputs {
  Input input, gradient;
  Inputs(Input input, Input gradient) : input(std::move(input)), gradient(std::move(gradient)) {}
};
using Pass = std::pair<std::string, std::string>;
struct StatePass { std::string key, args; };

inline int64_t row_stride(const Input& input) {
  const auto* direct = std::get_if<DirectRows>(&input);
  return direct ? direct->stride : 0;
}
inline Input input_rows(int64_t stride) {
  if (!stride) return PackedRows{};
  return DirectRows{stride};
}
inline std::string base_key(const Recipe& recipe) {
  return "g" + std::to_string(recipe.groups) + "_w" + std::to_string(recipe.wp) +
      "_c" + std::to_string(recipe.chunks) + "_d" + std::to_string(recipe.cochunks);
}
inline std::vector<Pass> describe(const Recipe& recipe, const Inputs& inputs) {
  const auto base = base_key(recipe);
  const int64_t x = row_stride(inputs.input), d = row_stride(inputs.gradient);
  const std::string direct_key = (x ? "_xr" + std::to_string(x) : "") + (d ? "_dr" + std::to_string(d) : "");
  const std::string direct_args = (x ? " --x-rs " + std::to_string(x) : "") + (d ? " --d-rs " + std::to_string(d) : "");
  const int64_t ci_passes = recipe.stride2 ? recipe.chunks / 4 : recipe.chunks / 2 + recipe.chunks % 2;
  const int64_t co_passes = recipe.cochunks / 2 + recipe.cochunks % 2;
  std::vector<Pass> passes;
  for (int64_t ci = 0; ci < ci_passes; ++ci) {
    for (int64_t co = 0; co < co_passes; ++co) {
      passes.emplace_back(base + "_p" + std::to_string(ci) + "_q" + std::to_string(co) + direct_key +
                              (recipe.stride2 ? "_s" : ""),
          "--groups " + std::to_string(recipe.groups) + " --wp " + std::to_string(recipe.wp) +
              " --chunks " + std::to_string(recipe.chunks) + " --cochunks " + std::to_string(recipe.cochunks) +
              " --ci-pass " + std::to_string(ci) + " --co-pass " + std::to_string(co) + direct_args +
              (recipe.stride2 ? " --s2 1" : ""));
    }
  }
  return passes;
}
inline StatePass state_pass(const Pass& pass) {
  // Only the drain changes. G stays interleaved with P/M/V in the existing S ABI.
  return {pass.first + "_g", pass.second + " --g-state 1"};
}
inline program_stream::Required<Recipe> require_program(Recipe recipe, const program_stream::Catalogue& catalogue) {
  auto selection = catalogue.select("conv3x3w_dw", std::nullopt);
  return {std::move(recipe), std::move(selection.needs)};
}
}  // namespace dw_stream
