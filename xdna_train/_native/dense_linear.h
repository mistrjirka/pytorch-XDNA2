#pragma once
#include "dense_state_order.h"

#include "adam_layout.h"
#include "pixel_columns.h"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dense_linear {
using adam_layout::layout_product;
using adam_layout::layout_sum;
constexpr int64_t kReduction = 64, kOutput = 128, kRows = 32;
constexpr int64_t kGroup = kRows * adam_layout::kCores;
constexpr int64_t kShimDimension = 1023, kShimStrideWords = (int64_t{1} << 20) - 1;
constexpr int64_t kTaskRepeats = 256;
// The output advances two K64 planes per shim iteration; each word is two BF16 lanes.
constexpr int64_t kSamplePanelGroups = kShimStrideWords / (2 * kGroup * kReduction / 2);

inline int64_t ceil_div(int64_t x, int64_t by) {
  if (x < 0 || by <= 0) throw std::invalid_argument("invalid dense dimension");
  return x / by + (x % by != 0);
}
inline int64_t round_up(int64_t x, int64_t by) {
  return layout_product(ceil_div(x, by), by);
}
inline int64_t samples(const std::vector<int64_t>& shape) {
  if (shape.empty() || std::any_of(shape.begin(), shape.end(), [](int64_t size) { return size < 0; }))
    throw std::invalid_argument("Linear requires a reduction dimension and nonnegative sizes");
  if (std::find(shape.begin(), shape.end() - 1, 0) != shape.end() - 1) return 0;
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < shape.size(); ++d) rows = layout_product(rows, shape[d]);
  return rows;
}

// BF16 master state is tiled before updates, not quantized. Only F/D packs are
// lossy. pack_half reads four P chunks in this ordering; dW writes the same
// G chunks with its own FP32 -> BF16 narrowing.
struct WeightLayout {
  int64_t k, o, k_padded, o_padded, chunks;
  std::optional<pixel_columns::Layout> fold;

  WeightLayout(int64_t input, int64_t output, std::optional<pixel_columns::Layout> columns = {})
      : k(input), o(output), k_padded(round_up(columns ? columns->physical_columns() : input, kOutput)),
        o_padded(round_up(output, kOutput)),
        chunks(layout_product(layout_product(k_padded / kReduction, o_padded / kOutput), 8)), fold(columns) {
    if (k <= 0 || o <= 0 || (fold && fold->logical_columns() != k))
      throw std::invalid_argument("invalid Linear weight geometry");
    (void)state_bytes();
  }
  int64_t panel_channels() const {
    const auto pitch=fold?fold->physical_columns()/fold->pixels():0;
    return dense_state_order::panel_channels(pitch);
  }
  int64_t state_chunks() const { return round_up(chunks, adam_layout::kCores); }
  int64_t state_bytes() const { return layout_product(state_chunks(), adam_layout::kInObj * 2); }

  std::optional<int64_t> logical_column(int64_t ci) const {
    if (fold) return fold->original_column(ci);
    return ci >= 0 && ci < k ? std::optional<int64_t>{ci} : std::nullopt;
  }
  int64_t physical_column(int64_t ci) const {
    if (ci < 0 || ci >= k) throw std::invalid_argument("Linear column out of bounds");
    return fold ? fold->physical_column(ci) : ci;
  }
  bool same_order(const WeightLayout& other) const {
    return k == other.k && o == other.o && k_padded == other.k_padded && o_padded == other.o_padded &&
        (fold ? other.fold && fold->same(*other.fold) : !other.fold);
  }
  struct Cell {
    int64_t chunk, lane;
    int64_t packed_element() const { return chunk * adam_layout::kChunk + lane; }
    int64_t state_element(int64_t field) const {
      if (field < 1 || field > 4) throw std::invalid_argument("invalid dense G/P/M/V field");
      return chunk * adam_layout::kInObj + field * adam_layout::kChunk + lane;
    }
  };
  Cell cell(int64_t co, int64_t ci) const {
    if (co < 0 || co >= o_padded || ci < 0 || ci >= k_padded)
      throw std::invalid_argument("dense coefficient out of bounds");
    return {dense_state_order::chunk(co,ci,k_padded,o_padded,panel_channels()),
            (((ci % 32) / 8 * 4 + (co % 32) / 8) * 8 + ci % 8) * 8 + co % 8};
  }

  // F reads ci-blocks within one co-block; D changes the input axis to co.
  // The transposition of each 8x8 coefficient tile happens in pack_half,
  // before the exponent groups are made. A DMA transpose of BFP is incorrect.
  int64_t p_chunk(bool transpose, int64_t block, int64_t reduction, int64_t half, int64_t slot) const {
    const auto n = transpose ? k_padded : o_padded;
    const auto r = transpose ? o_padded : k_padded;
    if (block < 0 || block >= n / kOutput || reduction < 0 || reduction >= r / kReduction ||
        half < 0 || half >= 2 || slot < 0 || slot >= 4)
      throw std::invalid_argument("dense pack half out of bounds");
    const auto co = transpose ? reduction * 64 + (slot / 2) * 32 : block * 128 + (2 * half + slot / 2) * 32;
    const auto ci = transpose ? block * 128 + half * 64 + (slot % 2) * 32 : reduction * 64 + (slot % 2) * 32;
    return cell(co, ci).chunk;
  }
};

// The sample ABI is shared by the fold, the F/dX window stage and dW.
// All rows outside batch and all padded channel lanes are zero. A folded
// matrix supplies the physical column count, including its internal holes.
struct SampleRows {
  int64_t batch, channels;
  int64_t groups() const { return ceil_div(batch, kGroup); }
  int64_t chunks() const { return ceil_div(channels, kReduction); }
  int64_t panel_groups() const { return std::min(kSamplePanelGroups,std::max<int64_t>(1,groups())); }
  int64_t bytes() const { return layout_product(layout_product(round_up(groups(),panel_groups()),chunks()), kGroup*kReduction*2); }
  int64_t element(int64_t row, int64_t channel) const {
    (void)bytes();
    if (row < 0 || channel < 0 || row / kGroup >= groups() || channel / kReduction >= chunks())
      throw std::invalid_argument("dense sample coordinate outside padded storage");
    const auto group=row/kGroup,p=panel_groups();
    const auto plane=(group/p*chunks()+channel/kReduction)*p+group%p;
    return (plane * kGroup + row % kGroup) * kReduction + channel % kReduction;
  }
};

// A single immutable ordering across every use of a parameter version.
// An existing live owner wins over all demands (including a later flush).
// A newly allocated, homogeneous root can choose its sole layout and use
// direct descriptors; heterogeneous roots start in logical column order.
inline WeightLayout canonical_weight(const std::vector<WeightLayout>& demands,
                                     const std::optional<WeightLayout>& live = {}) {
  if (demands.empty()) throw std::invalid_argument("dense root has no uses");
  const auto& first = demands.front();
  bool homogeneous = true;
  for (const auto& use : demands) {
    if (use.k != first.k || use.o != first.o)
      throw std::invalid_argument("dense shared weight shape changed");
    homogeneous &= first.same_order(use);
  }
  if (live) {
    if (live->k != first.k || live->o != first.o)
      throw std::invalid_argument("dense live weight shape changed");
    return *live;
  }
  return homogeneous ? first : WeightLayout(first.k, first.o);
}

// Reference coefficient mapping for checking address equivalence. Runtime
// instead changes the sample layout in fold/unfold so P/G never move.
struct CoefficientMap {
  WeightLayout state, consumer;
  CoefficientMap(WeightLayout canonical, WeightLayout requested)
      : state(std::move(canonical)), consumer(std::move(requested)) {
    if (state.k != consumer.k || state.o != consumer.o)
      throw std::invalid_argument("dense coefficient map changes logical shape");
  }
  bool direct() const { return state.same_order(consumer); }
  std::optional<WeightLayout::Cell> state_cell(int64_t co, int64_t ci) const {
    if (co < 0 || co >= consumer.o) return std::nullopt;
    if (auto logical = consumer.logical_column(ci))
      return state.cell(co, state.physical_column(*logical));
    return std::nullopt;
  }
  // Pack input is in each consumer's pre-BFP, BF16 order. Both F and D
  // read the same P cell; only their exponent formation axes differ.
  std::optional<WeightLayout::Cell> pack_cell(bool transpose, int64_t n, int64_t k) const {
    return transpose ? state_cell(k, n) : state_cell(n, k);
  }
  // Gather a dW contribution into canonical order before summation, never
  // scatter a projected contribution over the live G field.
  std::optional<WeightLayout::Cell> gradient_cell(int64_t canonical_co, int64_t canonical_ci) const {
    if (canonical_co < 0 || canonical_co >= state.o) return std::nullopt;
    if (auto logical = state.logical_column(canonical_ci))
      return consumer.cell(canonical_co, consumer.physical_column(*logical));
    return std::nullopt;
  }
};

enum class Direction { Forward, InputGradient };
struct ReductionPart { int64_t first, count; };
struct Plan {
  int64_t batch;
  WeightLayout weight;
  Direction direction;
  bool bias;

  Plan(int64_t rows, WeightLayout layout, Direction dir, bool with_bias)
      : batch(rows), weight(std::move(layout)), direction(dir), bias(with_bias) {
    if (rows < 0 || (transpose() && bias)) throw std::invalid_argument("invalid dense stage operands");
    (void)activation_bytes();
    (void)output_bytes();
    (void)weight_bytes();
    (void)core_iterations();
  }
  bool transpose() const { return direction == Direction::InputGradient; }
  int64_t groups() const { return ceil_div(batch, kGroup); }
  int64_t chunks() const { return (transpose() ? weight.o_padded : weight.k_padded) / kReduction; }
  int64_t blocks() const { return (transpose() ? weight.k_padded : weight.o_padded) / kOutput; }
  int64_t objects_per_block() const { return chunks() + int64_t(bias); }
  int64_t core_iterations() const { return layout_product(groups(), blocks()); }
  int64_t weight_bytes() const { return layout_product(layout_product(blocks(), objects_per_block()), adam_layout::kObj); }
  SampleRows activations() const { return {batch, transpose() ? weight.o_padded : weight.k_padded}; }
  SampleRows result() const { return {batch, transpose() ? weight.k_padded : weight.o_padded}; }
  int64_t activation_bytes() const { return activations().bytes(); }
  int64_t output_bytes() const { return result().bytes(); }
  // At 32 words/row, chunk planes within one group are 32,768 words
  // apart, below the 20-bit stride cap. Bound only the repeat dimension.
  int64_t reduction_parts() const { return ceil_div(chunks(), kShimDimension); }
  ReductionPart reduction_part(int64_t part) const {
    if (part < 0 || part >= reduction_parts()) throw std::invalid_argument("dense reduction part out of bounds");
    const int64_t first = part * kShimDimension;
    return {first, std::min(chunks() - first, kShimDimension)};
  }
  // This is one logical stage; parts never reset or narrow its accumulator.
  int64_t streams() const { return batch != 0; }
  std::string key() const {
    return "dense_b" + std::to_string(batch) + "_k" + std::to_string(chunks()) +
        "_n" + std::to_string(blocks()) + "_j" + std::to_string(bias);
  }
  std::string args() const {
    return "--dense-batch " + std::to_string(batch) + " --dense-chunks " + std::to_string(chunks()) +
        " --dense-blocks " + std::to_string(blocks()) + " --dense-bias " + std::to_string(bias);
  }
};

// A fold maps the source's logical flatten to the selected weight ordering.
// dX applies the inverse at its publication boundary. It never transposes
// an Adam state or aliases a BF16 lane with its neighbour.
struct SampleOrder {
  WeightLayout source, state;
  SampleOrder(WeightLayout from, WeightLayout to) : source(std::move(from)), state(std::move(to)) {
    if (source.k != state.k || source.o != state.o)
      throw std::invalid_argument("dense sample projection changes shape");
  }
  bool direct() const { return source.same_order(state); }
  // Identity covers an ordinary matrix, not a promise that the tensor is
  // already in packed sample rows. The caller separately checks the row owner.
  std::optional<int64_t> source_column(int64_t target) const {
    if (auto logical = state.logical_column(target)) return source.physical_column(*logical);
    return std::nullopt;
  }
  std::optional<int64_t> inverse_column(int64_t target) const {
    if (auto logical = source.logical_column(target)) return state.physical_column(*logical);
    return std::nullopt;
  }
};

// Bounded fold worker ABI. Caller proves this affine image plane from an
// actual published owner; a tensor view alone does not establish it.
struct FoldWorker {
  int64_t batch, channels, height, width, row_stride, padded_width, sample_stride, base, extent;
  WeightLayout state;
  bool inverse, image_zero;

  void validate() const {
    constexpr int64_t max_step = int64_t{1} << 21, slot_bytes = 28416;
    if (batch <= 0 || channels <= 0 || height <= 0 || width <= 0 || row_stride <= 0 ||
        padded_width < width || sample_stride <= 0 || base < 0 || extent <= 0 ||
        ((base | row_stride | sample_stride) & 1) || inverse != image_zero)
      throw std::invalid_argument("invalid dense fold image plane or padding");
    const int64_t pixels = layout_product(height, width), lanes = round_up(channels, 2);
    const int64_t last_row = layout_product(height - 1, padded_width);
    const int64_t end_in_sample = layout_product(layout_sum(last_row, width), row_stride);
    if (state.k != layout_product(channels, pixels) || row_stride < lanes || sample_stride < end_in_sample ||
        std::max({height, width, lanes / 2, state.k_padded / kReduction}) > kShimDimension ||
        layout_product(padded_width, row_stride) >= max_step ||
        layout_product(layout_product(pixels, lanes), 2) > slot_bytes ||
        layout_product(state.k_padded, 2) > slot_bytes ||
        layout_sum(layout_sum(base, layout_product(batch - 1, sample_stride)), end_in_sample - row_stride + lanes) > extent)
      throw std::invalid_argument("dense fold exceeds its bounded worker or BO geometry");
    (void)SampleRows{batch, state.k_padded}.bytes();
  }

  std::string describe(bool command) const {
    validate();
    const char* fields[] = {"batch", "channels", "height", "width", "row-stride", "padded-width", "sample-stride",
                            "base", "extent", "state-channels", "state-pixels", "inverse", "image-zero"};
    const int64_t values[] = {batch, channels, height, width, row_stride, padded_width, sample_stride, base,
                             extent, state.fold ? state.fold->channels() : 0, state.fold ? state.fold->pixels() : 0,
                             inverse, image_zero};
    // fold_worker itself is an image selector, not a stream CLI option.
    std::string out = command ? "" : "fold_worker";
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
      if (command) out += std::string(i ? " --fold-worker-" : "--fold-worker-") + fields[i] + " ";
      else out += "_";
      out += std::to_string(values[i]);
    }
    return out;
  }
  std::string key() const { return describe(false); }
  std::string args() const { return describe(true); }
};

struct Logical {
  std::vector<int64_t> shape, result;
  WeightLayout weight;
  int64_t batch;
  Direction direction;
  bool bias;
  std::optional<WeightLayout> selected;

  Logical(std::vector<int64_t> input_shape, int64_t k, int64_t o, int64_t dir, bool with_bias, bool folded)
      : shape(std::move(input_shape)), result(shape), weight(k,o,projection(shape,folded)),
        batch(folded ? shape.at(0) : samples(shape)), direction(dir ? Direction::InputGradient : Direction::Forward),
        bias(with_bias) {
    if (dir < 0 || dir > 1 || (dir && bias) || (!folded && shape.back()!=k))
      throw std::invalid_argument("invalid dense logical contraction");
    if (folded) result={batch,o}; else result.back()=o;
  }
  static std::optional<pixel_columns::Layout> projection(const std::vector<int64_t>& shape,bool folded) {
    if (!folded) return {};
    if (shape.size()!=4) throw std::invalid_argument("folded dense input is not an image");
    return pixel_columns::Layout(shape[1],layout_product(shape[2],shape[3]));
  }
  const std::vector<int64_t>& input_shape() const { return direction==Direction::Forward?shape:result; }
  const std::vector<int64_t>& output_shape() const { return direction==Direction::Forward?result:shape; }
};

struct Backward {
  Logical forward;
  bool need_weight, need_bias;
};

// A resolved root has one Adam state, one sample ordering per consumer,
// and one contribution per dW producer. Producer IDs identify graph-local
// gradient terms, not storage IDs. All terms drain into the canonical tiling.
struct RootPlan {
  struct Term {
    size_t producer;
    WeightLayout layout;
  };
  WeightLayout state;
  std::vector<SampleOrder> inputs;
  std::vector<std::pair<size_t, SampleOrder>> gradients;

  RootPlan(const std::vector<WeightLayout>& consumers, const std::vector<Term>& terms,
           const std::optional<WeightLayout>& live = {})
      : state(canonical_weight(consumers, live)) {
    inputs.reserve(consumers.size());
    for (const auto& use : consumers) inputs.emplace_back(use, state);
    gradients.reserve(terms.size());
    for (const auto& term : terms) {
      if (std::any_of(gradients.begin(), gradients.end(), [&term](const auto& other) {
            return other.first == term.producer;
          })) throw std::invalid_argument("duplicate dense gradient term");
      gradients.emplace_back(term.producer, SampleOrder(term.layout, state));
    }
  }
  Plan contraction(int64_t batch, Direction dir, bool bias = false) const { return Plan(batch, state, dir, bias); }
  SampleRows dw_x(int64_t batch) const { return contraction(batch, Direction::Forward).activations(); }
  SampleRows dw_dy(int64_t batch) const { return contraction(batch, Direction::InputGradient).activations(); }
  const SampleOrder& gradient_input(size_t producer) const {
    for (const auto& entry : gradients)
      if (entry.first == producer) return entry.second;
    throw std::invalid_argument("dense gradient producer was not declared");
  }
  int64_t adam_chunks() const { return state.state_chunks(); }
};
}  // namespace dense_linear
