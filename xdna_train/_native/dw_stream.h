#pragma once
#include "dense_state_order.h"

#include "program_stream.h"
#include "conv_input_geometry.h"
#include "pixel_columns.h"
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
// More input passes fit the existing engine when X uses direct rows. The
// packed group format retains its original bound and must never inherit this.
inline constexpr int64_t kMaxDirectInputChunks = 64;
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
    if (groups <= 0 || groups > kMaxGroups || wp <= 0 || chunks <= 0 ||
        chunks > (stride2 ? kMaxChunks : kMaxDirectInputChunks) ||
        cochunks <= 0 || cochunks > kMaxChunks || (stride2 && chunks % 4))
      throw std::invalid_argument("dW needs positive geometry and complete phase chunks");
  }
};
// Unpadded pixel/sample grid for the 1x1 map. A core row still owns 32
// output channels. All six columns hold independent input chunks; a core
// computes one tile (no dx axis). This covers 3x as many chunks as the old
// centre-tap projection without tripling the L1 X frame.
struct Map1x1 {
  static constexpr int64_t columns = 6, core_rows = 4, co_tile = 128;
  static constexpr int64_t ci_tile = columns * kKStep;
  static constexpr int64_t pass_values = ci_tile * co_tile;
  int64_t samples, cin, cout, panel;

  Map1x1(int64_t samples, int64_t cin, int64_t cout, int64_t panel=0) : samples(samples), cin(cin), cout(cout), panel(panel) {
    if (samples <= 0 || samples > kMaxGroups * kGroupOutRows || cin <= 0 || cout <= 0 ||
        input_passes() > INT64_MAX / (columns * 8 * 10240) / output_passes())
      throw std::invalid_argument("invalid 1x1 dW geometry or FP32 output extent");
  }
  static constexpr int64_t group_rows = 1024;
  int64_t groups() const { return (samples - 1) / group_rows + 1; }
  int64_t input_passes() const { return (cin - 1) / ci_tile + 1; }
  int64_t output_passes() const { return (cout - 1) / co_tile + 1; }
  int64_t passes() const { return input_passes() * output_passes(); }
  int64_t output_bytes() const { return passes() * pass_values * 4; }
  int64_t padded_cin() const { return (cin - 1) / co_tile * co_tile + co_tile; }
  int64_t gradient_chunks() const { return output_passes() * (padded_cin() / 64) * 8; }
  int64_t gradient_byte(int64_t ci, int64_t co, bool interleaved = false) const {
    if (ci < 0 || ci >= padded_cin() || co < 0 || co / co_tile >= output_passes())
      throw std::out_of_range("1x1 coefficient gradient coordinate");
    const auto chunk = panel ? dense_state_order::chunk(co,ci,padded_cin(),output_passes()*128,panel) : (((co / co_tile) * (padded_cin() / 64) + ci / 64) * 4 +
        (co % co_tile) / 32) * 2 + (ci % 64) / 32;
    const auto lane = ((((ci % 32) / 8) * 4 + (co % 32) / 8) * 8 + ci % 8) * 8 + co % 8;
    return chunk * (interleaved ? 10240 : 2048) + (interleaved ? 2048 : 0) + lane * 2;
  }
  int64_t group_task_count(int64_t x_rs, int64_t d_rs) const {
    if (x_rs <= 0 || d_rs <= 0 || x_rs >= kMaxDirectRowStride || d_rs >= kMaxDirectRowStride)
      throw std::invalid_argument("1x1 dW core-step stride requires blocked direct rows");
    // Even if a core-step stride fits, a group stride may not fit. At that
    // point point each task directly at its group's base address.
    constexpr int64_t limit = (int64_t(1) << 21) / kGroupOutRows;
    const int64_t groups_per_task = std::max(x_rs, d_rs) < limit ? 64 : 1;
    return (groups() - 1) / groups_per_task + 1;
  }
  // Co-major passes; inside each core maintain [ci8][co8][ci lane][co lane].
  // A 64ci x 32co core tile is two consecutive 1024-value Adam subtiles.
  int64_t word(int64_t ci, int64_t co) const {
    if (ci < 0 || ci >= cin || co < 0 || co >= cout)
      throw std::out_of_range("1x1 dW output coordinate");
    const auto pass = co / co_tile * input_passes() + ci / ci_tile;
    const auto chunk = (ci % ci_tile) / kKStep;
    const auto row_co = co % 32, slot_ci = ci % kKStep;
    const auto core = chunk * core_rows + co % co_tile / 32;
    return pass * pass_values + ((((core * 8 + slot_ci / 8) * 4 +
        row_co / 8) * 8 + slot_ci % 8) * 8 + row_co % 8);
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
inline Pass describe(const Map1x1& m, bool state = false, bool bias = false) {
  const auto n = [](int64_t x) { return std::to_string(x); };
  return {"map1x1_r" + n(m.samples) + "_c" + n(m.cin) + "_d" + n(m.cout) + (state ? "_G" : "") + (bias ? "_B" : "") + (m.panel ? "_p"+n(m.panel) : ""),
          "--map-rows " + n(m.samples) + " --map-cin " + n(m.cin) + " --map-cout " + n(m.cout) +
              (state ? " --map-state 1" : "") + (bias ? " --map-bias 1" : "") + (m.panel ? " --map-panel "+n(m.panel) : "")};
}
// Column zero sees every output channel (32 channels per core row).
// Publish from the first ci pass only, to a 128-channel padded side result.
struct BiasSum {
  static constexpr int64_t channels_per_pass = 128;
  int64_t channels;
  explicit BiasSum(int64_t channels) : channels(channels) {
    if (channels <= 0 || channels > INT64_MAX / 2 - channels_per_pass)
      throw std::invalid_argument("invalid attached dY sum channels");
  }
  int64_t output_bytes() const { return ((channels - 1) / channels_per_pass + 1) * channels_per_pass * 2; }
  int64_t offset_bytes(int64_t co_pass) const {
    if (co_pass < 0 || co_pass > (channels - 1) / channels_per_pass)
      throw std::out_of_range("attached dY sum output pass");
    return co_pass * channels_per_pass * 2;
  }
  Pass attach(const Pass& source) const {
    const auto c = std::to_string(channels);
    return {source.first + "_B" + c, source.second + " --bias-channels " + c};
  }
};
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
                                    bool stride2, Strips&& describe_strips, int64_t max_input_chunks = kMaxChunks) {
  if (max_input_chunks <= 0 || max_input_chunks > kMaxDirectInputChunks) return std::nullopt;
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
    if (plan.cin % kKStep || plan.cin > kMaxChunks * kKStep / 4 ||
        ((plan.h%2 || plan.w%2) && !conv_input_geometry::odd_phase_grid(plan.batch,plan.h,plan.w,plan.cin,plan.cout)))
      return std::nullopt;
    plan.h=conv_input_geometry::half_ceil(plan.h);
    plan.w=conv_input_geometry::half_ceil(plan.w);
    plan.cin *= 4;
  }
  if (weight[0] != plan.cout || weight[1] != plan.real_cin || gradient[0] != plan.batch ||
      gradient[2] != plan.h || gradient[3] != plan.w || plan.cin > max_input_chunks * kKStep ||
      plan.cout > kMaxChunks * kKStep) return std::nullopt;
  constexpr int64_t limit = kMaxGroups * kGroupOutRows;
  if (plan.batch > limit || plan.h > limit - 2 || plan.w > limit) return std::nullopt;
  // Wide grids use one direct strip. Stride two binds the forward's
  // guarded half-grid phase raster instead of a host-packed strip.
  if (plan.w + 2 > kMaxPackedWp) {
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
  if (recipe.chunks > kMaxChunks) {
    const auto* direct=std::get_if<DirectRows>(&inputs.input);
    if (!direct || (!direct->block_stride && direct->stride < recipe.chunks * kKStep))
      throw std::invalid_argument("wide dW input requires covering direct rows");
  }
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
inline StatePass state_pass(const Pass& pass, bool snapshot = false) {
  // G remains interleaved in S. A saved reader needs separate immutable rows.
  return {pass.first + "_g" + (snapshot ? "_R" : ""),
          pass.second + " --g-state 1" + (snapshot ? " --snapshot 1" : "")};
}
struct NativeFlat {};
struct PhaseFlat {};
struct CenterFlat {};
struct FourTapFlat { int64_t phase_stride; };
struct ColumnFlat { int64_t kernel; };
struct StemFlat { int64_t kernel, stride, padding; };
// A caller must also install the original-column host reader. This mapping
// is not permission to retag an ordinary center-gradient callback.
struct PixelFlat { pixel_columns::Layout columns; };
using FlatProjection = std::variant<NativeFlat, PhaseFlat, CenterFlat, FourTapFlat, ColumnFlat, StemFlat, PixelFlat>;
struct FlatGradient {
  int64_t cin, cout;
  FlatProjection projection;
  FlatGradient(int64_t cin, int64_t cout, FlatProjection projection = NativeFlat{})
      : cin(cin), cout(cout), projection(std::move(projection)) {
    const int64_t input_limit=std::holds_alternative<PixelFlat>(this->projection)?kMaxDirectInputChunks:kMaxChunks;
    if (cin <= 0 || cout <= 0 || cin > input_limit * kKStep || cout > kMaxChunks * kKStep ||
        (std::holds_alternative<PhaseFlat>(this->projection) && (cin % kKStep || cin > kMaxChunks * kKStep / 4)))
      throw std::invalid_argument("invalid flat dW gradient shape");
    if (const auto* pixels = std::get_if<PixelFlat>(&this->projection))
      if (pixels->columns.logical_columns() != cin || pixels->columns.physical_columns() > kMaxDirectInputChunks * kKStep)
        throw std::invalid_argument("flat pixel gradient differs from its original matrix");
    if (const auto* four = std::get_if<FourTapFlat>(&this->projection))
      if (four->phase_stride < cin || four->phase_stride > kMaxChunks * kKStep / 4)
        throw std::invalid_argument("invalid flat four-tap phase stride");
    if (const auto* columns = std::get_if<ColumnFlat>(&this->projection))
      if (columns->kernel <= 0 || columns->kernel > kMaxChunks * kKStep ||
          cin > kMaxChunks * kKStep / columns->kernel / columns->kernel)
        throw std::invalid_argument("invalid flat column projection");
    if (const auto* stem = std::get_if<StemFlat>(&this->projection))
      if (stem->kernel <= 0 || stem->kernel > 64 ||
          conv_input_geometry::stem_shift(stem->kernel, stem->stride, stem->padding, cin).channels > 64)
        throw std::invalid_argument("invalid flat stem projection");
  }
  int64_t kernel() const {
    if (std::holds_alternative<PixelFlat>(projection)) return 1;
    if (const auto* columns = std::get_if<ColumnFlat>(&projection)) return columns->kernel;
    if (const auto* stem = std::get_if<StemFlat>(&projection)) return stem->kernel;
    return std::holds_alternative<FourTapFlat>(projection) ? 4 : std::holds_alternative<CenterFlat>(projection) ? 1 : 3;
  }
  int64_t phase_stride() const {
    const auto* four = std::get_if<FourTapFlat>(&projection);
    return four ? four->phase_stride : 0;
  }
  int64_t values() const { return cin * cout * kernel() * kernel(); }
  bool same(const FlatGradient& other) const {
    if (cin != other.cin || cout != other.cout || projection.index() != other.projection.index() ||
        kernel() != other.kernel() || phase_stride() != other.phase_stride()) return false;
    if (const auto* pixels = std::get_if<PixelFlat>(&projection))
      return pixels->columns.same(std::get<PixelFlat>(other.projection).columns);
    const auto* stem = std::get_if<StemFlat>(&projection);
    const auto* other_stem = std::get_if<StemFlat>(&other.projection);
    return !stem || (stem->stride == other_stem->stride && stem->padding == other_stem->padding);
  }
  bool matches(const Plan& plan) const {
    const bool phase = std::holds_alternative<PhaseFlat>(projection);
    const auto* pixels = std::get_if<PixelFlat>(&projection);
    const int64_t effective = pixels ? pixels->columns.physical_columns() : std::holds_alternative<StemFlat>(projection) ? 64 :
        std::holds_alternative<ColumnFlat>(projection) ? cin * kernel() * kernel() :
        phase_stride() ? 4 * phase_stride() : phase ? 4 * cin : cin;
    return plan.stride2 == phase && plan.cin == effective && plan.cout == cout &&
           (!phase || plan.real_cin == cin) && plan.chunks == (effective + kKStep - 1) / kKStep &&
           plan.cochunks == (cout + kKStep - 1) / kKStep;
  }
  void validate(const Plan& plan) const {
    if (!matches(plan)) throw std::invalid_argument("flat dW projection does not match its producer");
  }
  StatePass raw_pass(int64_t ci_pass, int64_t co_pass) const {
    if (std::holds_alternative<ColumnFlat>(projection))
      return FlatGradient(cin * kernel() * kernel(), cout, CenterFlat{}).raw_pass(ci_pass, co_pass);
    const auto n = [](int64_t value) { return std::to_string(value); };
    const auto* stem = std::get_if<StemFlat>(&projection);
    const auto* pixels = std::get_if<PixelFlat>(&projection);
    const std::string pixel_key = pixels ? "_X" + n(pixels->columns.channels()) + "P" + n(pixels->columns.pixels()) : "";
    const std::string pixel_args = pixels ? " --raw-pixel-channels " + n(pixels->columns.channels()) +
        " --raw-pixels " + n(pixels->columns.pixels()) : "";
    const std::string stem_key = stem ? "_t" + n(stem->stride) + "_b" + n(stem->padding) : "";
    const std::string stem_args = stem ? " --raw-stem-stride " + n(stem->stride) + " --raw-stem-padding " + n(stem->padding) : "";
    const int64_t phase = std::holds_alternative<PhaseFlat>(projection);
    return {"raw_c" + n(cin) + "_o" + n(cout) + "_k" + n(kernel()) + "_p" + n(ci_pass) +
                "_q" + n(co_pass) + "_s" + n(phase) + (phase_stride() ? "_r" + n(phase_stride()) : "") + stem_key + pixel_key,
            "--raw-cin " + n(cin) + " --raw-cout " + n(cout) + " --raw-kernel " + n(kernel()) +
                " --raw-ci-pass " + n(ci_pass) + " --raw-co-pass " + n(co_pass) + " --raw-s2 " + n(phase) +
                (phase_stride() ? " --raw-phase-stride " + n(phase_stride()) : "") + stem_args + pixel_args};
  }
  StatePass pass(const Pass& source) const {
    if (std::holds_alternative<ColumnFlat>(projection))
      return FlatGradient(cin * kernel() * kernel(), cout, CenterFlat{}).pass(source);
    const auto* stem = std::get_if<StemFlat>(&projection);
    if (stem)
      return {source.first + "_F" + std::to_string(cin) + "x" + std::to_string(cout) + "_K" +
                  std::to_string(stem->kernel) + "S" + std::to_string(stem->stride) + "P" + std::to_string(stem->padding),
              source.second + " --flat-cin " + std::to_string(cin) + " --flat-cout " + std::to_string(cout) +
                  " --flat-kernel " + std::to_string(stem->kernel) + " --flat-stem-stride " +
                  std::to_string(stem->stride) + " --flat-stem-padding " + std::to_string(stem->padding)};
    if (const auto* pixels = std::get_if<PixelFlat>(&projection))
      return {source.first + "_F" + std::to_string(cin) + "x" + std::to_string(cout) + "_K1X" +
                  std::to_string(pixels->columns.channels()) + "P" + std::to_string(pixels->columns.pixels()),
              source.second + " --flat-cin " + std::to_string(cin) + " --flat-cout " + std::to_string(cout) +
                  " --flat-kernel 1 --flat-pixel-channels " + std::to_string(pixels->columns.channels()) +
                  " --flat-pixels " + std::to_string(pixels->columns.pixels())};
    const bool center = std::holds_alternative<CenterFlat>(projection);
    const std::string suffix = phase_stride() ? "_K4R" + std::to_string(phase_stride()) : center ? "_K1" : "";
    const std::string options = phase_stride() ? " --flat-kernel 4 --flat-phase-stride " + std::to_string(phase_stride())
                                              : center ? " --flat-kernel 1" : "";
    return {source.first + "_F" + std::to_string(cin) + "x" + std::to_string(cout) + suffix,
            source.second + " --flat-cin " + std::to_string(cin) + " --flat-cout " + std::to_string(cout) + options};
  }
};
inline program_stream::Required<Recipe> require_program(Recipe recipe, const program_stream::Catalogue& catalogue) {
  auto selection = catalogue.select("conv3x3w_dw", std::nullopt);
  return {std::move(recipe), std::move(selection.needs)};
}
}  // namespace dw_stream
