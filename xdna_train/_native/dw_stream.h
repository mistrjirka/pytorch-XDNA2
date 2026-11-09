#pragma once

#include "program_stream.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace dw_stream {
inline constexpr int64_t kMaxChunks = 32, kMaxGroups = 1024, kKStep = 64, kGroupOutRows = 2048;
// Direct rows of this many bf16 channels or more are packed. Each group is
// its own task at its own base offset (weight_update.dw_sequence), so the
// widest DMA dimension stride is one core step of rows: dw_layout.STEP (64)
// rows of `stride` channels, which must stay below 2^20 32-bit words.
inline constexpr int64_t kMaxDirectRowStride = (int64_t(1) << 21) / 64;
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
// Rows the dW reads in place: chunk c at channel 64 c of a row of `stride`
// channels; block_stride > 0: 128-channel blocks that many elements apart
// (a stage output wider than one block).
struct DirectRows {
  int64_t stride, block_stride;
  explicit DirectRows(int64_t stride, int64_t block_stride = 0) : stride(stride), block_stride(block_stride) {
    if (stride <= 0 || block_stride < 0 || (block_stride && stride != 2 * kKStep))
      throw std::invalid_argument("direct dW rows need a positive stride (128 with blocks)");
  }
};
using Input = std::variant<PackedRows, DirectRows>;
struct Inputs {
  Input input, gradient;
  Inputs(Input input, Input gradient) : input(std::move(input)), gradient(std::move(gradient)) {}
};
using Pass = std::pair<std::string, std::string>;
struct StatePass { std::string key, args; };
using Shape = std::array<int64_t, 4>;
struct Plan {
  int64_t batch = 0, cin = 0, cout = 0, h = 0, w = 0;
  int64_t strips = 1, strip_out = 0, grid_w = 0;
  int64_t groups = 0, wp = 0, chunks = 0, cochunks = 0;
  int64_t x_rs = 0, d_rs = 0, x_bs = 0, d_bs = 0;
  // Host-written direct rows (a wide grid has no packed format).
  bool x_host = false, d_host = false;
  bool stride2 = false;
  int64_t real_cin = 0;
  // Geometry precedes physical row binding. Empty passes are not absent work.
  std::vector<Pass> passes;
};

// The packed operand format holds windows of at most this padded width.
inline constexpr int64_t kMaxPackedWp = 66;
// Rows a direct operand keeps after its last group (weight_update.direct_tail):
// the last step's windows start 2 wp rows in and span 64 + 2 rows.
inline int64_t direct_tail(int64_t wp) { return std::max<int64_t>(2182 - kGroupOutRows, 2 * wp + 2) + kKStep; }

template <class Strips>
inline std::optional<Plan> geometry(const Shape& input, const Shape& gradient, const Shape& weight,
                                    bool stride2, Strips&& describe_strips) {
  for (const auto* shape : {&input, &gradient, &weight})
    for (const auto size : *shape) if (size <= 0) return std::nullopt;
  if (weight[2] != 3 || weight[3] != 3) return std::nullopt;
  Plan plan;
  plan.batch = input[0];
  plan.cin = plan.real_cin = input[1];
  plan.h = input[2];
  plan.w = input[3];
  plan.cout = gradient[1];
  plan.stride2 = stride2;
  if (stride2) {
    if (plan.cin % kKStep || plan.h % 2 || plan.w % 2 || plan.cin > kMaxChunks * kKStep / 4)
      return std::nullopt;
    plan.h /= 2;
    plan.w /= 2;
    plan.cin *= 4;
  }
  if (weight[0] != plan.cout || weight[1] != plan.real_cin || gradient[0] != plan.batch ||
      gradient[2] != plan.h || gradient[3] != plan.w || plan.cin > kMaxChunks * kKStep ||
      plan.cout > kMaxChunks * kKStep) return std::nullopt;
  constexpr int64_t limit = kMaxGroups * kGroupOutRows;
  if (plan.batch > limit || plan.h > limit - 2 || plan.w > limit) return std::nullopt;
  // A stride-1 grid wider than one packed window is read as one wide strip:
  // the forward's wide-grid rows in place, else host-written rows (no packed
  // format at that width). Other grids use the caller's strip policy.
  if (!stride2 && plan.w + 2 > kMaxPackedWp) {
    plan.strips = 1;
    plan.strip_out = plan.grid_w = plan.w;
  } else {
    const auto tiles = describe_strips(plan.w);
    plan.strips = tiles.s;
    plan.strip_out = tiles.so;
    plan.grid_w = tiles.wg;
  }
  if (plan.grid_w <= 0 || plan.grid_w > limit - 2) return std::nullopt;
  plan.wp = plan.grid_w + 2;
  int64_t rows = 1;
  for (const int64_t factor : {plan.batch, plan.strips, plan.h + 2, plan.wp}) {
    if (factor <= 0 || factor > limit / rows) return std::nullopt;
    rows *= factor;
  }
  plan.groups = rows / kGroupOutRows + (rows % kGroupOutRows != 0);
  plan.chunks = plan.cin / kKStep + (plan.cin % kKStep != 0);
  plan.cochunks = plan.cout / kKStep + (plan.cout % kKStep != 0);
  return plan;
}
inline Recipe recipe(const Plan& plan) { return {plan.groups, plan.wp, plan.chunks, plan.cochunks, plan.stride2}; }


inline int64_t row_stride(const Input& input) {
  const auto* direct = std::get_if<DirectRows>(&input);
  return direct ? direct->stride : 0;
}
inline int64_t block_stride(const Input& input) {
  const auto* direct = std::get_if<DirectRows>(&input);
  return direct ? direct->block_stride : 0;
}
inline Input input_rows(int64_t stride, int64_t block_stride = 0) {
  if (!stride) return PackedRows{};
  return DirectRows{stride, block_stride};
}
inline std::string base_key(const Recipe& recipe) {
  return "g" + std::to_string(recipe.groups) + "_w" + std::to_string(recipe.wp) +
      "_c" + std::to_string(recipe.chunks) + "_d" + std::to_string(recipe.cochunks);
}
inline std::vector<Pass> describe(const Recipe& recipe, const Inputs& inputs) {
  const auto base = base_key(recipe);
  const int64_t x = row_stride(inputs.input), d = row_stride(inputs.gradient);
  const int64_t xb = block_stride(inputs.input), db = block_stride(inputs.gradient);
  auto part = [](const char* tag, int64_t v) { return v ? std::string(tag) + std::to_string(v) : std::string(); };
  const std::string direct_key = part("_xr", x) + part("_xb", xb) + part("_dr", d) + part("_db", db);
  const std::string direct_args = part(" --x-rs ", x) + part(" --x-bs ", xb) + part(" --d-rs ", d) + part(" --d-bs ", db);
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
