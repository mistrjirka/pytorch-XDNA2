#pragma once

#include "program_stream.h"
#include "forward_row_values.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace window_stream {
struct Descriptor {
  int64_t groups = 0, wp = 0, chunks = 0;
  int64_t in_cin = 0;                             // _i: one direct-rows source this wide
  std::vector<std::pair<int64_t, int64_t>> srcs;  // _s: (chunks, row width) per source
  std::vector<int64_t> classes;                   // _t: chunks per tap class
  int64_t prologue = 0;                           // _p: bitmask of prologue chunk kinds (1: "_p")
  bool narrow = false;
  int64_t epilogue = 0;                           // _e
  bool mat = false;
  int64_t out_rs = 0, add = 0;                    // _o, _a
  bool stats = false;                             // _b
  int64_t coef = 0, coef_slot = 10;               // _k[b]N[sS]
  bool coef_bwd = false;
  int64_t epi_dot = 0, phase = 0, merge = 0, pool = 0, split = 0, kernel = 0;  // _d _x _y _v _u _f
  bool max = false;                               // _r
  int64_t fold = 0, unfold = 0;                   // _h _j

  program_stream::WindowSelectors selectors() const {
    return {merge, split, fold, unfold, coef, phase, pool, add, mat, max, prologue, stats, epilogue};
  }
  void apply_selectors(const program_stream::WindowSelectors& selectors) {
    merge = selectors[program_stream::selector_index("merge")];
    split = selectors[program_stream::selector_index("split")];
    fold = selectors[program_stream::selector_index("fold")];
    unfold = selectors[program_stream::selector_index("unfold")];
    coef = selectors[program_stream::selector_index("coef")];
    phase = selectors[program_stream::selector_index("phase")];
    pool = selectors[program_stream::selector_index("pool")];
    add = selectors[program_stream::selector_index("add")];
    mat = selectors[program_stream::selector_index("mat")];
    max = selectors[program_stream::selector_index("maxp")];
    prologue = selectors[program_stream::selector_index("prologue")];
    stats = selectors[program_stream::selector_index("stats")];
    epilogue = selectors[program_stream::selector_index("epilogue")];
  }

  std::string key() const {
    auto n = [](int64_t v) { return std::to_string(v); };
    std::string k = "g" + n(groups) + "_w" + n(wp) + "_c" + n(chunks);
    if (in_cin) k += "_i" + n(in_cin);
    for (size_t j = 0; j < srcs.size(); ++j) k += (j ? "-" : "_s") + n(srcs[j].first) + "x" + n(srcs[j].second);
    for (size_t j = 0; j < classes.size(); ++j) k += (j ? "-" : "_t") + n(classes[j]);
    if (prologue) k += prologue == 1 ? "_p" : "_p" + n(prologue);
    if (narrow) k += "_n";
    if (epilogue) k += "_e" + n(epilogue);
    if (mat) k += "_m";
    if (out_rs) k += "_o" + n(out_rs);
    if (add) k += "_a" + n(add);
    if (stats) k += "_b";
    if (coef) k += "_k" + std::string(coef_bwd ? "b" : "") + n(coef) + (coef_slot != 10 ? "s" + n(coef_slot) : "");
    if (epi_dot) k += "_d" + n(epi_dot);
    if (phase) k += "_x" + n(phase);
    if (merge) k += "_y" + n(merge);
    if (pool) k += "_v" + n(pool);
    if (split) k += "_u" + n(split);
    if (kernel) k += "_f" + n(kernel);
    if (max) k += "_r";
    if (fold) k += "_h" + n(fold);
    if (unfold) k += "_j" + n(unfold);
    return k;
  }
  std::string args() const {
    auto n = [](int64_t v) { return std::to_string(v); };
    std::string a = "--groups " + n(groups) + " --wp " + n(wp) + " --chunks " + n(chunks);
    if (in_cin) a += " --in-cin " + n(in_cin);
    for (size_t j = 0; j < srcs.size(); ++j) a += (j ? "," : " --srcs ") + n(srcs[j].first) + ":" + n(srcs[j].second);
    for (size_t j = 0; j < classes.size(); ++j) a += (j ? "," : " --classes ") + n(classes[j]);
    if (prologue) a += " --prologue " + n(prologue);
    if (narrow) a += " --narrow 1";
    if (epilogue) a += " --epilogue " + n(epilogue);
    if (mat) a += " --mat 1";
    if (out_rs) a += " --out-rs " + n(out_rs);
    if (add) a += " --add " + n(add);
    if (stats) a += " --stats 1";
    if (coef) a += " --coef " + n(coef) + (coef_bwd ? " --coef-bwd 1" : "") + (coef_slot != 10 ? " --coef-slot " + n(coef_slot) : "");
    if (epi_dot) a += " --epi-dot " + n(epi_dot);
    if (phase) a += " --phase " + n(phase);
    if (merge) a += " --merge " + n(merge);
    if (pool) a += " --pool " + n(pool);
    if (split) a += " --split " + n(split);
    if (kernel) a += " --kernel " + n(kernel);
    if (max) a += " --max 1";
    if (fold) a += " --fold " + n(fold);
    if (unfold) a += " --unfold " + n(unfold);
    return a;
  }
};
using InputLayouts = std::array<forward_row_values::InputLayout, 2>;

struct DirectRows {
  int64_t stride;
  explicit DirectRows(int64_t stride) : stride(stride) {
    if (stride <= 0) throw std::runtime_error("matrix rows need a positive stride");
  }
};
struct SourceRows {
  std::vector<std::pair<int64_t, int64_t>> values;
  explicit SourceRows(std::vector<std::pair<int64_t, int64_t>> values) : values(std::move(values)) {
    if (this->values.empty() || std::any_of(this->values.begin(), this->values.end(), [](const auto& source) {
          return source.first <= 0 || source.second <= 0;
        })) throw std::runtime_error("matrix rows need declared source chunks and strides");
  }
};
struct MatrixOperands {
  int64_t chunks;
  std::variant<DirectRows, SourceRows> rows;
  std::optional<std::array<int64_t, 5>> classes;
  int64_t prologue, kernel;
};
struct MatrixRows {
  int64_t groups, wp;
  bool narrow;
  program_stream::WindowFeatures features;
  std::optional<MatrixOperands> fixed_inputs;
  MatrixRows(int64_t groups, int64_t wp, bool narrow, program_stream::WindowFeatures features,
             std::optional<MatrixOperands> fixed_inputs = std::nullopt)
      : groups(groups), wp(wp), narrow(narrow), features(features), fixed_inputs(std::move(fixed_inputs)) {
    if (groups <= 0 || wp <= 0) throw std::runtime_error("matrix rows need a positive grid");
  }
};
inline MatrixOperands matrix_operands(window_inputs::Layout layout) {
  MatrixOperands inputs{layout.chunks,
      layout.direct_dense ? std::variant<DirectRows, SourceRows>{DirectRows{layout.sources.at(0).second}}
                          : std::variant<DirectRows, SourceRows>{SourceRows{std::move(layout.sources)}},
      std::nullopt, layout.prologue_mask, 0};
  if (layout.identity_chunks) inputs.classes = std::array<int64_t, 5>{layout.dense_chunks, layout.identity_chunks, 0, 0, 0};
  return inputs;
}
inline std::optional<window_inputs::EpilogueLayout> bind_epilogue(const MatrixRows& recipe, int64_t mask, int64_t dot) {
  if (!recipe.features.test(program_stream::selector_index("epilogue"))) return std::nullopt;
  if (mask <= 0 || dot < 0) throw std::runtime_error("backward window mask layout is undeclared");
  return window_inputs::EpilogueLayout{mask, dot};
}
inline Descriptor describe(const MatrixRows& recipe, MatrixOperands inputs,
                           const std::optional<window_inputs::EpilogueLayout>& epilogue = std::nullopt) {
  if (inputs.chunks <= 0) throw std::runtime_error("matrix rows need positive input chunks");
  Descriptor stream;
  stream.groups = recipe.groups;
  stream.wp = recipe.wp;
  stream.narrow = recipe.narrow;
  stream.chunks = inputs.chunks;
  if (const auto* direct = std::get_if<DirectRows>(&inputs.rows)) stream.in_cin = direct->stride;
  else {
    stream.srcs = std::move(std::get<SourceRows>(inputs.rows).values);
    int64_t remaining = inputs.chunks;
    for (const auto& source : stream.srcs) {
      if (source.first > remaining) throw std::runtime_error("matrix source chunks exceed their declaration");
      remaining -= source.first;
    }
    if (remaining) throw std::runtime_error("matrix source chunks do not cover their declaration");
  }
  if (inputs.classes) {
    int64_t remaining = inputs.chunks;
    for (int64_t count : *inputs.classes) {
      if (count < 0 || count > remaining) throw std::runtime_error("matrix tap classes differ from their input chunks");
      remaining -= count;
    }
    if (remaining) throw std::runtime_error("matrix tap classes do not cover their input chunks");
    stream.classes.assign(inputs.classes->begin(), inputs.classes->end());
  }
  stream.prologue = inputs.prologue;
  stream.kernel = inputs.kernel;
  stream.stats = recipe.features.test(program_stream::selector_index("stats"));
  if (recipe.features.test(program_stream::selector_index("epilogue")) != bool(epilogue))
    throw std::runtime_error("matrix epilogue layout differs from its declaration");
  if (epilogue) {
    if (epilogue->mask_stride <= 0 || epilogue->dot_stride < 0) throw std::runtime_error("matrix epilogue layout is invalid");
    stream.epilogue = epilogue->mask_stride;
    stream.epi_dot = epilogue->dot_stride;
  }
  if (program_stream::window_features(stream.selectors()) != recipe.features)
    throw std::runtime_error("window features changed after declaration");
  return stream;
}

// These are numerical engine recipes, not graph roles or source compositions.
// Binding source layouts later must not revisit mutable executor geometry.
struct Convolution {
  int64_t groups, wp, channels;
  bool narrow, bias, pointwise, statistics;
  Convolution(int64_t groups, int64_t wp, int64_t channels, bool narrow, bool bias, bool pointwise, bool statistics)
      : groups(groups), wp(wp), channels(channels), narrow(narrow), bias(bias), pointwise(pointwise), statistics(statistics) {
    if (groups <= 0 || wp <= 0 || channels <= 0 || channels % 64)
      throw std::runtime_error("normal convolution needs a positive grid and whole channel chunks");
  }
};
struct Sum {
  int64_t groups, wp, channels;
  Sum(int64_t groups, int64_t wp, int64_t channels) : groups(groups), wp(wp), channels(channels) {
    if (groups <= 0 || wp <= 0 || channels <= 0 || channels % 64)
      throw std::runtime_error("normal sum needs a positive grid and whole channel chunks");
  }
};
using Normal = std::variant<Convolution, Sum>;

inline program_stream::WindowSelectors selectors(const Convolution& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("prologue")] = recipe.pointwise ? 2 : 1;
  fields[program_stream::selector_index("stats")] = recipe.statistics;
  return fields;
}
inline program_stream::WindowSelectors sum_selectors() {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("prologue")] = 1;
  fields[program_stream::selector_index("add")] = 2;
  return fields;
}
inline program_stream::WindowSelectors selectors(const Sum&) { return sum_selectors(); }
inline program_stream::WindowSelectors selectors(const Normal& recipe) {
  return std::visit([](const auto& value) { return selectors(value); }, recipe);
}

inline Descriptor describe(const Convolution& recipe, const InputLayouts& inputs) {
  const auto& input = inputs[0];
  if (!input.blocks || input.blocks > uint64_t(recipe.channels) || input.row_stride <= 0 ||
      recipe.channels % int64_t(input.blocks) || (recipe.channels / int64_t(input.blocks)) % 64)
    throw std::runtime_error("forward window has an invalid source layout");
  const int64_t per = recipe.channels / int64_t(input.blocks);
  if (input.row_stride < per) throw std::runtime_error("forward window source rows overlap channels");
  const int64_t chunks = recipe.channels / 64, total = chunks + int64_t(recipe.bias);
  MatrixOperands operands{total, DirectRows{input.row_stride}, std::nullopt,
                          recipe.pointwise ? 2 : 1, 0};
  if (input.blocks != 1 || recipe.bias) {
    std::vector<std::pair<int64_t, int64_t>> sources;
    for (size_t block = 0; block < input.blocks; ++block) sources.emplace_back(per / 64, input.row_stride);
    if (recipe.bias) sources.emplace_back(1, 64);
    operands.rows = SourceRows{std::move(sources)};
  }
  if (recipe.pointwise) operands.classes = std::array<int64_t, 5>{0, total, 0, 0, 0};
  else if (recipe.bias) operands.classes = std::array<int64_t, 5>{chunks, 1, 0, 0, 0};
  return describe(MatrixRows{recipe.groups, recipe.wp, recipe.narrow,
                             program_stream::window_features(selectors(recipe))}, std::move(operands));
}

inline Descriptor describe(const Sum& recipe, const InputLayouts& inputs) {
  if (!inputs[0].blocks || !inputs[1].blocks || inputs[0].row_stride <= 0 || inputs[1].row_stride <= 0)
    throw std::runtime_error("normal sum needs declared source row strides");
  Descriptor stream;
  stream.groups = recipe.groups;
  stream.wp = recipe.wp;
  stream.chunks = recipe.channels / 64;
  stream.srcs = {{stream.chunks, inputs[0].row_stride}, {stream.chunks, inputs[1].row_stride}};
  stream.apply_selectors(selectors(recipe));
  return stream;
}
inline Descriptor describe(const Normal& recipe, const InputLayouts& inputs) {
  return std::visit([&](const auto& value) { return describe(value, inputs); }, recipe);
}
}  // namespace window_stream
