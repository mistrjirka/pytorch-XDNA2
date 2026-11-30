#pragma once

#include "program_stream.h"
#include "forward_row_values.h"
#include "pixel_columns.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace window_stream {
// Compact pool rows keep the existing half-grid ABI. A final group writes
// device-zeroed pixels through the furthest permitted legacy reader.
inline int64_t compact_pool_suffix(int64_t batch, int64_t h, int64_t pitch,
                                   int64_t channels, int64_t read_rows) {
  constexpr int64_t win = 198, limit = int64_t(1) << 20;
  if (batch <= 0 || h < 60 || h % 2 || pitch < 4 || pitch % 2 || pitch > win/2 || (channels != 64 && channels != 128))
    return 0;
  const auto ip = (h+2)*pitch, op = (h/2+2)*(pitch/2+1);
  if (ip >= limit/(channels/2) || op >= limit/channels) return 0;
  return std::max<int64_t>(1, (read_rows - batch*op + 2047)/2048);
}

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
  // A sum's statistics (the reduce fragment): the same stream option (_b,
  // --stats 1) as a conv's, its own selector.
  bool reduce = false;
  int64_t coef = 0, coef_slot = 10;               // _k[b]N[sS]
  int coef_bwd = 0;  // 1: BN backward coefficients; 2: ordered dX bias fold
  int64_t epi_dot = 0, phase = 0, merge = 0, pool = 0, split = 0, kernel = 0;  // _d _x _y _v _u _f
  bool epi_phases = false;
  int64_t block_replay = 0;  // block-major resident replay: one template per op,
  // replayed per channel block with only address patches and queue pushes
  // (every block-varying port is banked through logical regions).
  int64_t pool_compact = 0;  // number of device-zeroed 2048-pixel suffix groups
  bool max = false;                               // _r
  int64_t fold = 0, unfold = 0;                   // _h _j
  int64_t pixel_stride = 0;                       // _J: inverse fold, zero means broadcast
  // _zN[t][s][c][T][S][C][a][g]: each tile leaves as N tag-7 exports (C
  // regions 0..N-1), whose packets may request the named unary operations
  // (capitals: their backwards; a abs, g sgn). _qS: a saved window of S-channel rows per tile (Xe),
  // what the backwards read.
  int64_t exports = 0;
  bool tanh = false, sigmoid = false, clamp = false;
  bool tanh_backward = false, sigmoid_backward = false, clamp_backward = false;
  bool abs = false, sgn = false, channel_sum = false, log_sigmoid = false, channel_layout = false;
  bool log_sigmoid_backward = false;
  int64_t saved = 0, saved_buffer = 0;
  // _lW: a sum's per-source operations, byte j for source j (conv3x3w
  // combine): bits 0-1 the operation (0 add, 1 multiply, 2 subtract), bits 2-5 a channel
  // broadcast count. Selects the combine engine.
  int64_t combine = 0;
  // _D: the prologue objects may request the exact x / c mode (divide fragment).
  bool divide = false;
  bool bn_dx = false, bn_bias = false;

  program_stream::WindowSelectors selectors() const {
    program_stream::WindowSelectors fields =  {merge, split, fold, unfold, coef, phase, pool, add, mat, max, prologue, stats, epilogue, tanh, sigmoid, clamp,
            tanh_backward, sigmoid_backward, clamp_backward, combine, reduce, abs, sgn, divide, channel_sum, log_sigmoid, channel_layout, log_sigmoid_backward};
    fields[program_stream::selector_index("bn_dx")] = bn_dx;
    fields[program_stream::selector_index("bn_bias")] = bn_bias;
    return fields;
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
    reduce = selectors[program_stream::selector_index("reduce")];
    epilogue = selectors[program_stream::selector_index("epilogue")];
    tanh = selectors[program_stream::selector_index("tanh")];
    sigmoid = selectors[program_stream::selector_index("sigmoid")];
    clamp = selectors[program_stream::selector_index("clamp")];
    tanh_backward = selectors[program_stream::selector_index("tanh_backward")];
    sigmoid_backward = selectors[program_stream::selector_index("sigmoid_backward")];
    clamp_backward = selectors[program_stream::selector_index("clamp_backward")];
    combine = selectors[program_stream::selector_index("combine")];
    abs = selectors[program_stream::selector_index("abs")];
    sgn = selectors[program_stream::selector_index("sgn")];
    divide = selectors[program_stream::selector_index("divide")];
    channel_sum = selectors[program_stream::selector_index("channel_sum")];
    log_sigmoid = selectors[program_stream::selector_index("log_sigmoid")];
    channel_layout = selectors[program_stream::selector_index("channel_layout")];
    log_sigmoid_backward = selectors[program_stream::selector_index("log_sigmoid_backward")];
    bn_dx = selectors[program_stream::selector_index("bn_dx")];
    bn_bias = selectors[program_stream::selector_index("bn_bias")];
  }

  bool admits_epi_phases() const {
    const auto valid_stride = [](int64_t stride) { return stride > 0 && stride < 1024; };
    if (!epilogue || chunks < 3 || !classes.empty() || narrow || stats || epi_dot || exports ||
        saved || saved_buffer || kernel || out_rs || wp > 66 || groups <= 0 || groups > 512 ||
        !valid_stride(epilogue)) return false;
    if (srcs.empty())
      return valid_stride(in_cin) && in_cin >= 64*chunks && (chunks >= 4 || prologue || in_cin != 192);
    int64_t remaining = chunks;
    for (const auto& [n, stride] : srcs) {
      if (n <= 0 || n > remaining || !valid_stride(stride) || n*64 > stride || (n % 2 && n != remaining)) return false;
      remaining -= n;
    }
    return remaining == 0;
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
    if (stats || reduce || bn_bias) k += "_b";
    if (coef) k += "_k" + std::string(coef_bwd == 2 ? "v" : coef_bwd ? "b" : "") + n(coef) + (coef_slot != 10 ? "s" + n(coef_slot) : "");
    if (epi_dot) k += "_d" + n(epi_dot);
    if (phase) k += "_x" + n(phase);
    if (merge) k += "_y" + n(merge);
    if (pool) k += "_v" + n(pool);
    if (pool_compact) k += "_V" + n(pool_compact);
    if (epi_phases) k += "_E";
    if (split) k += "_u" + n(split);
    if (kernel) k += "_f" + n(kernel);
    if (max) k += "_r";
    if (fold) k += "_h" + n(fold);
    if (unfold) k += "_j" + n(unfold);
    if (pixel_stride) k += "_J" + n(pixel_stride);
    if (exports)
      k += "_z" + n(exports) + (tanh ? "t" : "") + (sigmoid ? "s" : "") + (clamp ? "c" : "") + (tanh_backward ? "T" : "") +
           (sigmoid_backward ? "S" : "") + (clamp_backward ? "C" : "") + (abs ? "a" : "") + (sgn ? "g" : "") + (channel_sum ? "R" : "") + (log_sigmoid ? "L" : "") + (channel_layout ? "P" : "") + (log_sigmoid_backward ? "G" : "");
    if (saved) k += "_q" + n(saved);
    if (saved_buffer) k += "_Q" + n(saved_buffer);
    if (combine) k += "_l" + n(combine);
    if (divide) k += "_D";
    if (bn_dx) k += "_bn_dx";
    if (block_replay) k += "_R" + n(block_replay);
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
    if (stats || reduce || bn_bias) a += " --stats 1";
    if (coef) a += " --coef " + n(coef) + (coef_bwd ? " --coef-bwd " + n(coef_bwd) : "") + (coef_slot != 10 ? " --coef-slot " + n(coef_slot) : "");
    if (epi_dot) a += " --epi-dot " + n(epi_dot);
    if (phase) a += " --phase " + n(phase);
    if (merge) a += " --merge " + n(merge);
    if (pool) a += " --pool " + n(pool);
    if (pool_compact) a += " --pool-compact " + n(pool_compact);
    if (block_replay) a += " --block-replay " + n(block_replay);
    if (epi_phases) a += " --epi-phases 1";
    if (split) a += " --split " + n(split);
    if (kernel) a += " --kernel " + n(kernel);
    if (max) a += " --max 1";
    if (fold) a += " --fold " + n(fold);
    if (unfold) a += " --unfold " + n(unfold);
    if (pixel_stride) a += " --pixel-stride " + n(pixel_stride);
    if (exports) a += " --exports " + n(exports);
    if (tanh) a += " --tanh 1";
    if (sigmoid) a += " --sigmoid 1";
    if (clamp) a += " --clamp 1";
    if (tanh_backward) a += " --tanh-backward 1";
    if (sigmoid_backward) a += " --sigmoid-backward 1";
    if (clamp_backward) a += " --clamp-backward 1";
    if (abs) a += " --abs 1";
    if (sgn) a += " --sgn 1";
    if (channel_sum) a += " --channel-sum 1";
    if (log_sigmoid) a += " --log-sigmoid 1";
    if (channel_layout) a += " --channel-layout 1";
    if (log_sigmoid_backward) a += " --log-sigmoid-backward 1";
    if (saved) a += " --saved " + n(saved);
    if (saved_buffer) a += " --saved-buffer " + n(saved_buffer);
    if (combine) a += " --combine " + n(combine);
    if (divide) a += " --divide 1";
    if (bn_dx) a += " --bn-dx 1";
    return a;
  }
};
// The ordinary narrow C drain writes 64 BF16 lanes for every pixel
// (conv3x3w c_tap, both worker passes). It is not a mask by logical C.
inline bool owns_plain_c3_word(const Descriptor& stream,const window_inputs::OutputBuffer& out,
                               int64_t group_rows,int64_t channels,bool fresh) {
  if(!fresh || channels!=3 || !stream.narrow || stream.groups<=0 || stream.groups%2 || group_rows<=0 ||
      stream.kernel || stream.out_rs || stream.exports || stream.saved || stream.saved_buffer ||
      stream.block_replay || stream.epi_dot || stream.epi_phases) return false;
  auto selectors=stream.selectors();
  selectors[program_stream::selector_index("prologue")]=0;
  if(std::any_of(selectors.begin(),selectors.end(),[](auto field){return field!=0;}))return false;
  const auto& rows=out.rows;
  constexpr size_t pixel_bytes=64*sizeof(uint16_t);
  if(out.blocks!=1 || rows.strips!=1 || rows.row_stride!=64 || rows.wp!=stream.wp || rows.rows<=0 ||
      rows.base<0 || out.lead%4 || size_t(rows.base)!=out.lead/2 || out.lead>out.written ||
      out.written>out.block_bytes || out.block_bytes!=rows.bytes) return false;
  const auto span=out.written-out.lead;
  const auto pixels=span/pixel_bytes;
  return span%pixel_bytes==0 && pixels>=size_t(rows.rows) && pixels%size_t(group_rows)==0 &&
      pixels/size_t(group_rows)==size_t(stream.groups);
}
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
// Tagged unary exports of a stream's tiles (conv3x3w exports): each tile
// leaves as `count` exports whose packets may request the named operations.
// A backward reads a saved window per tile (Descriptor::saved).
struct Exports {
  int64_t count = 0;
  bool tanh = false, sigmoid = false, clamp = false;
  bool tanh_backward = false, sigmoid_backward = false, clamp_backward = false;
  bool abs = false, sgn = false, channel_sum = false, log_sigmoid = false, channel_layout = false;
  bool log_sigmoid_backward = false;
  bool backward() const { return tanh_backward || sigmoid_backward || clamp_backward || log_sigmoid_backward; }
  bool any() const { return tanh || sigmoid || clamp || abs || sgn || channel_sum || log_sigmoid || channel_layout || backward(); }
  void include_outputs(const Exports& other) {
    count += other.count;
    tanh |= other.tanh; sigmoid |= other.sigmoid; clamp |= other.clamp;
    tanh_backward |= other.tanh_backward; sigmoid_backward |= other.sigmoid_backward; clamp_backward |= other.clamp_backward;
    abs |= other.abs; sgn |= other.sgn; channel_sum |= other.channel_sum; log_sigmoid |= other.log_sigmoid;
    channel_layout |= other.channel_layout;
    log_sigmoid_backward |= other.log_sigmoid_backward;
  }
  void select(program_stream::WindowSelectors& fields) const {
    fields[program_stream::selector_index("tanh")] = tanh;
    fields[program_stream::selector_index("sigmoid")] = sigmoid;
    fields[program_stream::selector_index("clamp")] = clamp;
    fields[program_stream::selector_index("tanh_backward")] = tanh_backward;
    fields[program_stream::selector_index("sigmoid_backward")] = sigmoid_backward;
    fields[program_stream::selector_index("clamp_backward")] = clamp_backward;
    fields[program_stream::selector_index("abs")] = abs;
    fields[program_stream::selector_index("sgn")] = sgn;
    fields[program_stream::selector_index("channel_sum")] = channel_sum;
    fields[program_stream::selector_index("log_sigmoid")] = log_sigmoid;
    fields[program_stream::selector_index("channel_layout")] = channel_layout;
    fields[program_stream::selector_index("log_sigmoid_backward")] = log_sigmoid_backward;
  }
  // Copies the exports onto a stream. A saved window serves a backward
  // operation or the next channel block of a layout copy.
  void apply(Descriptor& stream, int64_t saved, int64_t saved_buffer = 0) const {
    if (count < 0 || count > 4 || bool(count) != any() || (backward() && !saved) ||
        (saved && !backward() && !channel_layout) || saved < 0 ||
        saved_buffer < 0 || bool(saved_buffer) != log_sigmoid_backward ||
        (log_sigmoid_backward && (tanh_backward || sigmoid_backward || clamp_backward)))
      throw std::runtime_error("window exports need 1..4 named operations and compatible saved-window inputs");
    stream.exports = count;
    stream.tanh = tanh;
    stream.sigmoid = sigmoid;
    stream.clamp = clamp;
    stream.tanh_backward = tanh_backward;
    stream.sigmoid_backward = sigmoid_backward;
    stream.clamp_backward = clamp_backward;
    stream.abs = abs;
    stream.sgn = sgn;
    stream.channel_sum = channel_sum;
    stream.log_sigmoid = log_sigmoid;
    stream.channel_layout = channel_layout;
    stream.log_sigmoid_backward = log_sigmoid_backward;
    stream.saved = saved;
    stream.saved_buffer = saved_buffer;
  }
};
// A materialize tile has two 64-channel bands. One input chunk fills only
// its first band. Export ranges must not read the uninitialized second band.
struct Materialize {
  int64_t groups, wp, chunks;
  Exports exports;
  Materialize(int64_t groups, int64_t wp, int64_t chunks, Exports outputs)
      : groups(groups), wp(wp), chunks(chunks), exports(outputs) {
    if (groups <= 0 || wp <= 0 || chunks < 1 || chunks > 2 || outputs.count < 1 || outputs.count > 4 ||
        !outputs.any())
      throw std::runtime_error("materialize exports need a grid, one/two source chunks and outputs");
  }
};
inline program_stream::WindowSelectors selectors(const Materialize& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("mat")] = 1;
  recipe.exports.select(fields);
  return fields;
}
inline program_stream::WindowFeatures features(const Materialize& recipe) {
  return program_stream::window_features(selectors(recipe));
}
inline Descriptor describe(const Materialize& recipe, forward_row_values::InputLayout input,
                           int64_t saved = 0, int64_t saved_buffer = 0) {
  if (input.blocks != 1 || (input.row_stride != 64 && input.row_stride != 128) || recipe.chunks > input.row_stride / 64)
    throw std::runtime_error("materialize input rows do not cover its source chunks");
  Descriptor stream;
  stream.groups = recipe.groups; stream.wp = recipe.wp; stream.chunks = recipe.chunks;
  stream.in_cin = input.row_stride;
  stream.apply_selectors(selectors(recipe));
  recipe.exports.apply(stream, saved, saved_buffer);
  return stream;
}
struct MatrixRows {
  int64_t groups, wp;
  bool narrow;
  program_stream::WindowFeatures features;
  std::optional<MatrixOperands> fixed_inputs;
  Exports exports{};  // its features() include their operations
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
inline program_stream::WindowFeatures features(const MatrixRows& recipe) {
  program_stream::WindowSelectors fields{};
  recipe.exports.select(fields);
  return recipe.features | program_stream::window_features(fields);
}
// saved: the row stride of the saved window a backward export reads (0: none).
inline Descriptor describe(const MatrixRows& recipe, MatrixOperands inputs,
                           const std::optional<window_inputs::EpilogueLayout>& epilogue = std::nullopt,
                           int64_t saved = 0, int64_t saved_buffer = 0) {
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
  recipe.exports.apply(stream, saved, saved_buffer);
  if (program_stream::window_features(stream.selectors()) != features(recipe))
    throw std::runtime_error("window features changed after declaration");
  return stream;
}

// Each tap source names a logical input layout or a constant row format.
// The same ordered records supply source chunks and class counts.
struct InputRows { size_t input; int64_t chunks, tap_class; };
struct IncompleteTapRows : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct FixedRows { int64_t chunks, stride, tap_class; };
using TapSource = std::variant<InputRows, FixedRows>;
struct TapRows {
  MatrixRows matrix;
  std::vector<TapSource> sources;
  int64_t prologue, kernel;
  TapRows(MatrixRows matrix, std::vector<TapSource> sources, int64_t prologue, int64_t kernel)
      : matrix(std::move(matrix)), sources(std::move(sources)), prologue(prologue), kernel(kernel) {
    if (this->matrix.fixed_inputs || this->sources.empty()) throw std::runtime_error("tap rows need one source recipe");
    int64_t previous = 0, remaining = std::numeric_limits<int64_t>::max();
    for (const auto& source : this->sources) {
      std::visit([&](const auto& value) {
        if (value.chunks <= 0 || value.chunks > remaining || value.tap_class < previous || value.tap_class > 4)
          throw std::runtime_error("tap sources need positive chunks in class order");
        remaining -= value.chunks;
        previous = value.tap_class;
      }, source);
      if (const auto* fixed = std::get_if<FixedRows>(&source); fixed && fixed->stride <= 0)
        throw std::runtime_error("fixed tap rows need a positive stride");
    }
  }
};
template <class Layouts>
inline Descriptor describe(const TapRows& recipe, const Layouts& layouts,
                           const std::optional<window_inputs::EpilogueLayout>& epilogue = std::nullopt) {
  int64_t chunks = 0;
  std::array<int64_t, 5> classes{};
  std::vector<std::pair<int64_t, int64_t>> sources;
  for (const auto& source : recipe.sources) {
    std::visit([&](const auto& value) {
      chunks += value.chunks;
      classes[size_t(value.tap_class)] += value.chunks;
      if constexpr (std::is_same_v<std::decay_t<decltype(value)>, InputRows>) {
        const auto& layout = layouts.at(value.input);
        if (!layout.blocks || layout.blocks > uint64_t(value.chunks) || layout.row_stride <= 0 ||
            value.chunks % int64_t(layout.blocks))
          throw IncompleteTapRows("tap input rows are undeclared or incomplete: operand=" + std::to_string(value.input) +
                                  " chunks=" + std::to_string(value.chunks) + " blocks=" + std::to_string(layout.blocks) +
                                  " stride=" + std::to_string(layout.row_stride));
        const int64_t per = value.chunks / int64_t(layout.blocks);
        if (per > layout.row_stride / 64) throw std::runtime_error("tap input rows overlap channels");
        for (size_t block = 0; block < layout.blocks; ++block) sources.emplace_back(per, layout.row_stride);
      } else sources.emplace_back(value.chunks, value.stride);
    }, source);
  }
  MatrixOperands operands{chunks, DirectRows{sources.at(0).second}, std::nullopt, recipe.prologue, recipe.kernel};
  if (sources.size() > 1) operands.rows = SourceRows{std::move(sources)};
  if (std::any_of(classes.begin() + 1, classes.end(), [](int64_t count) { return count != 0; })) operands.classes = classes;
  return describe(recipe.matrix, std::move(operands), epilogue);
}
inline TapRows convolution_taps(int64_t groups, int64_t wp, int64_t channels, bool narrow, bool bias,
                                bool pointwise, bool statistics) {
  if (channels <= 0 || channels % 64) throw std::runtime_error("normal convolution needs whole channel chunks");
  program_stream::WindowSelectors fields{};
  const int64_t prologue = pointwise ? 2 : 1;
  fields[program_stream::selector_index("prologue")] = prologue;
  fields[program_stream::selector_index("stats")] = statistics;
  std::vector<TapSource> sources{InputRows{0, channels / 64, pointwise ? 1 : 0}};
  if (bias) sources.push_back(FixedRows{1, 64, 1});
  return {MatrixRows{groups, wp, narrow, program_stream::window_features(fields)}, std::move(sources), prologue, 0};
}
struct Convolution {
  TapRows taps;
  Exports exports{};
  Convolution(int64_t groups, int64_t wp, int64_t channels, bool narrow, bool bias, bool pointwise, bool statistics)
      : taps(convolution_taps(groups, wp, channels, narrow, bias, pointwise, statistics)) {}
};
// combine: the two sources' operations (Descriptor::combine, 0 a plain sum).
struct Sum {
  int64_t groups, wp, channels, combine;
  Exports exports{};  // forward unary exports of its one 64-channel plane
  bool statistics = false;  // per-channel sums of its one plane (a mean)
  bool divide = false;      // its prologue divides by a constant (the divide fragment)
  // Output rows wider than its planes (_o): a one-plane copy written at a
  // channel offset of whole-block rows (a narrow cat part's dW copy).
  int64_t output_stride = 0;
  Sum(int64_t groups, int64_t wp, int64_t channels, int64_t combine = 0)
      : groups(groups), wp(wp), channels(channels), combine(combine) {
    if (groups <= 0 || wp <= 0 || channels <= 0 || channels % 64)
      throw std::runtime_error("normal sum needs a positive grid and whole channel chunks");
    // Two sources: bytes 0 and 1 only, each operation 0 / 1 / 2 (add,
    // multiply, subtract) and a broadcast count <= 8 (conv3x3w.stream_schedule
    // checks the same).
    for (int j = 0; j < 2; ++j) {
      const int64_t mode = combine >> (8 * j) & 0xff;
      if ((mode & 3) > 2 || (mode >> 2) > 8) throw std::runtime_error("invalid sum source operation");
    }
    if (combine < 0 || combine >> 16) throw std::runtime_error("sum operations name only its two sources");
  }
};
using Normal = std::variant<Convolution, Sum>;

inline program_stream::WindowSelectors selectors(const Convolution& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("prologue")] = recipe.taps.prologue;
  fields[program_stream::selector_index("stats")] = recipe.taps.matrix.features.test(program_stream::selector_index("stats"));
  // The image must compile each operation an export packet may request.
  recipe.exports.select(fields);
  return fields;
}
inline program_stream::WindowSelectors sum_selectors() {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("prologue")] = 1;
  fields[program_stream::selector_index("add")] = 2;
  return fields;
}
inline program_stream::WindowSelectors selectors(const Sum& recipe) {
  auto fields = sum_selectors();
  fields[program_stream::selector_index("combine")] = recipe.combine;
  fields[program_stream::selector_index("reduce")] = recipe.statistics;
  fields[program_stream::selector_index("divide")] = recipe.divide;
  recipe.exports.select(fields);
  return fields;
}
inline program_stream::WindowSelectors selectors(const Normal& recipe) {
  return std::visit([](const auto& value) { return selectors(value); }, recipe);
}

inline Descriptor describe(const Convolution& recipe, const InputLayouts& inputs) {
  auto stream = describe(recipe.taps, inputs);
  if (recipe.exports.backward()) throw std::runtime_error("forward conv exports have no saved window");
  recipe.exports.apply(stream, 0);
  return stream;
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
  if (recipe.exports.backward()) throw std::runtime_error("forward sum exports have no saved window");
  if (recipe.exports.count && stream.chunks != 1) throw std::runtime_error("sum exports need one 64-channel plane");
  // Statistics: one stream sums at most two planes (one 128-channel block).
  if (recipe.statistics && stream.chunks > 2) throw std::runtime_error("sum statistics need at most two 64-channel planes");
  if (recipe.output_stride && (recipe.output_stride < 64 * stream.chunks || recipe.output_stride % 128))
    throw std::runtime_error("sum output rows hold every plane, whole blocks");
  stream.out_rs = recipe.output_stride;
  recipe.exports.apply(stream, 0);
  return stream;
}
inline Descriptor describe(const Normal& recipe, const InputLayouts& inputs) {
  return std::visit([&](const auto& value) { return describe(value, inputs); }, recipe);
}
struct Split {
  int64_t groups, wp, chunks, height, output_stride;
  Split(int64_t groups, int64_t wp, int64_t chunks, int64_t height, int64_t output_stride = 0)
      : groups(groups), wp(wp), chunks(chunks), height(height), output_stride(output_stride) {
    if (groups <= 0 || wp <= 0 || chunks <= 0 || height <= 0 || output_stride < 0)
      throw std::runtime_error("split needs declared geometry");
  }
};
inline program_stream::WindowSelectors selectors(const Split& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("split")] = recipe.height;
  return fields;
}
inline Descriptor describe(const Split& recipe, int64_t stride) {
  if (stride <= 0) throw std::runtime_error("split input row stride is undeclared");
  Descriptor stream;
  stream.groups = recipe.groups;
  stream.wp = recipe.wp;
  stream.chunks = recipe.chunks;
  stream.in_cin = stride;
  stream.out_rs = recipe.output_stride;
  stream.apply_selectors(selectors(recipe));
  return stream;
}
// Fold gathers pixels in pixel-major channel order, not NCHW flatten order.
// Broadcast repeats one sample row. It is a spatial mean's gradient, not the
// inverse permutation of FoldPixels.
struct PixelCopyGeometry {
  int64_t batch, height, width, chunks, output_stride;
  PixelCopyGeometry(int64_t batch, int64_t height, int64_t width, int64_t chunks, int64_t output_stride)
      : batch(batch), height(height), width(width), chunks(chunks), output_stride(output_stride) {
    const int64_t limit = std::numeric_limits<int64_t>::max() / 2;
    if (batch <= 0 || height <= 0 || height > 64 || width <= 0 || width > limit - 2 ||
        chunks <= 0 || chunks > limit / 64 || output_stride < chunks * 64)
      throw std::runtime_error("pixel copy needs a positive grid and whole channel chunks");
    if (batch > limit / (chunks * 64) || batch * (chunks * 64) % 256)
      throw std::runtime_error("pixel copy transfers must contain whole 256-element DMA objects");
    // Check BF16 storage extents before binding addresses or multiplying strides.
    extent((height + 2), width + 2);
    extent(batch, extent((height + 2) * (width + 2), output_stride));
    extent(batch, extent(9, output_stride));
  }
  static int64_t extent(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0 || a > (std::numeric_limits<int64_t>::max() / 2) / b)
      throw std::runtime_error("pixel copy storage extent overflows");
    return a * b;
  }
};
// Pixel copies move whole 64-channel chunks. Partial logical chunks are
// zero-padded before folding and excluded by the following coefficient map.
inline int64_t pixel_channels(int64_t channels) {
  return pixel_columns::padded_channels(channels);
}
inline std::optional<int64_t> spatial_channels(int64_t batch, int64_t channels, int64_t height, int64_t width,
                                                int64_t maximum) {
  if (batch <= 0 || channels <= 0 || channels > maximum || height <= 0 || height > 64 ||
      width <= 0 || maximum <= 0 || width > maximum / height) return std::nullopt;
  const int64_t padded = pixel_channels(channels);
  if (padded > maximum / (height * width)) return std::nullopt;
  // Each physical block is a separate DMA transfer, not one combined image.
  const int64_t first = std::min<int64_t>(128, padded), last = (padded - 1) % 128 + 1;
  if ((batch % 4) * (first / 64) % 4 || (batch % 4) * (last / 64) % 4) return std::nullopt;
  return padded;
}
inline int64_t folded_channels(int64_t channels, int64_t height, int64_t width) {
  return PixelCopyGeometry::extent(pixel_channels(channels), PixelCopyGeometry::extent(height, width));
}
struct FoldPixels {
  PixelCopyGeometry grid;
  explicit FoldPixels(PixelCopyGeometry grid) : grid(std::move(grid)) {
    const int64_t pixels = PixelCopyGeometry::extent(this->grid.height, this->grid.width);
    if (this->grid.output_stride % pixels || this->grid.output_stride / pixels < this->grid.chunks * 64)
      throw std::runtime_error("pixel fold output rows must hold every pixel's channels");
  }
};
struct BroadcastPixels {
  PixelCopyGeometry grid;
  explicit BroadcastPixels(PixelCopyGeometry grid) : grid(std::move(grid)) {}
};
struct UnfoldPixels {
  PixelCopyGeometry grid;
  int64_t channels, pixel_stride;
  UnfoldPixels(PixelCopyGeometry grid, int64_t channels)
      : grid(std::move(grid)), channels(channels), pixel_stride(pixel_channels(channels)) {
    if (pixel_stride < this->grid.chunks * 64)
      throw std::runtime_error("inverse pixel fold needs a whole pixel channel group");
    PixelCopyGeometry::extent(pixel_stride, PixelCopyGeometry::extent(this->grid.height, this->grid.width));
  }
};
inline program_stream::WindowSelectors selectors(const FoldPixels& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("fold")] = recipe.grid.height;
  return fields;
}
inline program_stream::WindowSelectors selectors(const BroadcastPixels& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("unfold")] = recipe.grid.height;
  return fields;
}
inline program_stream::WindowSelectors selectors(const UnfoldPixels& recipe) {
  program_stream::WindowSelectors fields{};
  fields[program_stream::selector_index("unfold")] = recipe.grid.height;
  return fields;
}
template <class Pixels>
inline Descriptor describe_pixel_copy(const Pixels& recipe, int64_t input_stride) {
  const auto& grid = recipe.grid;
  if (input_stride < grid.chunks * 64)
    throw std::runtime_error("pixel copy input rows do not cover their channel chunks");
  const int64_t rows = std::is_same_v<Pixels, FoldPixels>
      ? PixelCopyGeometry::extent(grid.height + 2, grid.width + 2) : 9;
  PixelCopyGeometry::extent(grid.batch, PixelCopyGeometry::extent(rows, input_stride));
  Descriptor stream;
  stream.groups = grid.batch; stream.wp = grid.width + 2; stream.chunks = grid.chunks;
  stream.in_cin = input_stride; stream.out_rs = grid.output_stride;
  if constexpr (std::is_same_v<Pixels, UnfoldPixels>) {
    if (input_stride < PixelCopyGeometry::extent(recipe.pixel_stride, PixelCopyGeometry::extent(grid.height, grid.width)))
      throw std::runtime_error("inverse pixel fold source stride does not cover its pixel groups");
    stream.pixel_stride = recipe.pixel_stride;
  }
  stream.apply_selectors(selectors(recipe));
  return stream;
}
inline Descriptor describe(const FoldPixels& recipe, int64_t input_stride) {
  return describe_pixel_copy(recipe, input_stride);
}
inline Descriptor describe(const BroadcastPixels& recipe, int64_t input_stride) {
  return describe_pixel_copy(recipe, input_stride);
}
inline Descriptor describe(const UnfoldPixels& recipe, int64_t input_stride) {
  return describe_pixel_copy(recipe, input_stride);
}
inline program_stream::WindowFeatures features(const UnfoldPixels& recipe) {
  return program_stream::window_features(selectors(recipe));
}
inline program_stream::WindowFeatures features(const FoldPixels& recipe) {
  return program_stream::window_features(selectors(recipe));
}
inline program_stream::WindowFeatures features(const BroadcastPixels& recipe) {
  return program_stream::window_features(selectors(recipe));
}
inline program_stream::WindowFeatures features(const TapRows& recipe) { return features(recipe.matrix); }
inline program_stream::WindowFeatures features(const Normal& recipe) { return program_stream::window_features(selectors(recipe)); }
inline program_stream::WindowFeatures features(const Split& recipe) { return program_stream::window_features(selectors(recipe)); }
template <class Recipe>
inline program_stream::Required<Recipe> require_program(Recipe recipe, const program_stream::Catalogue& catalogue) {
  auto selection = catalogue.select_features("conv3x3w", features(recipe));
  return {std::move(recipe), std::move(selection.needs)};
}
}  // namespace window_stream
