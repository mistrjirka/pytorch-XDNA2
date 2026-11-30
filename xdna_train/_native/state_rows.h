#pragma once

#include "parameter_pack_layout.h"
#include "state_fields.h"
#include "state_field_mapping.h"
#include "bf16_gather.h"
#include <mutex>
#include <unordered_map>

namespace state_rows {
constexpr size_t kValues = 256, kControlWords = 32 + kValues;
constexpr size_t kInputWords = adam_layout::kInObj;
constexpr size_t kRegion = size_t(1) << 28;

struct Initialize {};
struct Gather { size_t window; };
struct Finish {};
using Phase = std::variant<Initialize, Gather, Finish>;
using Copy=bf16_gather::Copy;
struct SourceWindow { parameter_pack::SourceView view; std::vector<Copy> copies; };

// Keep the original valid compiler descriptor, but reuse it whenever its
// relative DMA schedule is identical. BO bindings supply absolute offsets.
template<class Window>
std::pair<std::string,std::string> reusable_stream(const Window& window,const Phase& phase,
                                                    std::vector<size_t> finish) {
  std::string signature;
  const auto append=[&](size_t value) {signature.append(reinterpret_cast<const char*>(&value),sizeof(value));};
  if(std::holds_alternative<Initialize>(phase)) append(0);
  else if(const auto* gather=std::get_if<Gather>(&phase)) {
    append(1);
    const auto& input=window.sources.at(gather->window);
    append(input.copies.size());
    for(const auto& copy:input.copies) {
      append(copy.source-input.view.offset/2); append(copy.target); append(copy.values);
    }
  } else {
    append(2);
    for(const auto value:finish) append(value);
  }
  using Entry=std::pair<std::string,std::string>;
  static std::mutex mutex;
  static std::unordered_map<std::string,Entry> representatives;
  std::lock_guard<std::mutex> lock(mutex);
  auto found=representatives.find(signature);
  if(found!=representatives.end())return found->second;
  return representatives.emplace(std::move(signature),Entry{window.key(phase),window.args(phase)}).first->second;
}

struct Geometry {
  int64_t batch, channels, height, width, read_rows;
  size_t wp, stride, blocks, block_words, words, values;

  Geometry(int64_t b, int64_t c, int64_t h, int64_t w, int64_t rows)
      : batch(b), channels(c), height(h), width(w), read_rows(rows) {
    using adam_layout::layout_product;
    using adam_layout::layout_sum;
    if (b <= 0 || c <= 0 || h <= 0 || w <= 0 || rows <= 0)
      throw std::invalid_argument("state rows require positive image geometry");
    wp = size_t(layout_sum(w, 2));
    const auto padded = layout_product(layout_product(b, layout_sum(h, 2)), int64_t(wp));
    if (rows < padded) throw std::invalid_argument("state rows omit padded image rows");
    stride = c <= 64 ? 64 : 128;
    blocks = size_t(c / 128 + (c % 128 != 0));
    block_words = size_t(layout_product(layout_sum(rows, layout_sum(int64_t(wp), 1)), int64_t(stride)));
    words = size_t(layout_product(int64_t(blocks), int64_t(block_words)));
    values = size_t(layout_product(layout_product(b, c), layout_product(h, w)));
    const auto chunks = int64_t(values / adam_layout::kChunk + (values % adam_layout::kChunk != 0));
    (void)layout_product(int64_t(words), 2);
    (void)layout_product(layout_product(chunks, int64_t(kInputWords)), 2);
  }
  size_t tiles() const { return words / kValues + (words % kValues != 0); }
  size_t state_bytes() const {
    return (values / adam_layout::kChunk + (values % adam_layout::kChunk != 0)) * kInputWords * 2;
  }
  std::optional<int64_t> logical_index(size_t word) const {
    if (word >= words) return std::nullopt;
    const size_t block = word / block_words, local = word % block_words;
    const size_t origin = (wp + 1) * stride;
    if (local < origin) return std::nullopt;
    const size_t pixel = (local - origin) / stride;
    const size_t batch_index = pixel / (size_t(height + 2) * wp);
    const size_t within = pixel % (size_t(height + 2) * wp);
    const size_t y = within / wp, x = within % wp;
    const size_t channel = block * 128 + (local - origin) % stride;
    if (batch_index >= size_t(batch) || channel >= size_t(channels) || y >= size_t(height) || x >= size_t(width))
      return std::nullopt;
    return int64_t(((batch_index * size_t(channels) + channel) * size_t(height) + y) * size_t(width) + x);
  }
};

struct Window {
  Geometry geometry;
  state_fields::Field field;
  state_fields::Order order;
  std::optional<state_field_mapping::Read> view;
  size_t first, count;
  std::vector<uint16_t> controls;
  std::vector<SourceWindow> sources;

  Window(Geometry shape, state_fields::Field role, state_fields::Order layout, size_t start, size_t length,
         std::optional<state_field_mapping::Read> source_view=std::nullopt)
      : geometry(shape), field(role), order(layout), view(std::move(source_view)), first(start), count(length) {
    if (std::holds_alternative<state_fields::Dense>(order))
      throw std::invalid_argument("convolution row gather does not accept a Dense state owner");
    // Bound: one state tile per AIE core per dispatch (adam_layout::kCores
    // = 8 columns x 4 rows; the parameter_pack finish stage runs one tile
    // on each core). Batches tile the state in ceil(tiles / kCores) windows.
    if (size_t(field) >= 3 || !count || count > size_t(adam_layout::kCores) ||
        first >= geometry.tiles() || count > geometry.tiles() - first)
      throw std::invalid_argument("state row window exceeds its declared tiles");
    if (view && state_field_mapping::sizes(*view)!=std::array<int64_t,4>{geometry.batch,geometry.channels,geometry.height,geometry.width})
      throw std::invalid_argument("state row source view differs from its logical image");
    const auto* native = std::get_if<state_fields::Native>(&order);
    if (native) {
      if (native->cin<=0 || native->cout<=0 || native->cin%128 || native->cout%128)
        throw std::invalid_argument("native state rows have invalid source geometry");
      const auto values=adam_layout::layout_product(adam_layout::layout_product(native->cin,native->cout),9);
      if (view ? values!=state_field_mapping::source(*view).root_values :
          (native->cin!=geometry.channels || native->cout!=geometry.batch || geometry.height!=3 || geometry.width!=3))
        throw std::invalid_argument("native state rows differ from their source image");
    }
    controls.assign(32 * kControlWords, 0);
    std::vector<Copy> copies;
    for (size_t tile = 0; tile < 32; ++tile) {
      auto* control = controls.data() + tile * kControlWords;
      control[28] = 3; // int32 header field14, little-endian BF16-word transport.
      std::fill(control + 32, control + kControlWords, uint16_t(0xffff));
      if (tile >= count) continue;
      std::array<std::optional<size_t>,kValues> words{};
      for (size_t lane = 0; lane < kValues; ++lane) {
        const auto logical = geometry.logical_index((first + tile) * kValues + lane);
        if (!logical) continue;
        const auto source_index=view ? state_field_mapping::storage_index(*view,*logical) : logical;
        if (!source_index) continue;
        const size_t ordinal = size_t(native
            ? parameter_matrix::state_ordinal(native->cin, native->cout, 3, *source_index, parameter_matrix::StateOrder::Tiled)
            : *source_index);
        words[lane]=parameter_pack::parameter_word(int64_t(ordinal))+size_t(field)*adam_layout::kChunk;
      }
      const auto gathered=bf16_gather::gather_words(words,source_bytes()/2);
      std::copy(gathered.indices.begin(),gathered.indices.end(),control+32);
      for(const auto& part:gathered.inputs)
        copies.push_back({part.source,(tile+1)*kInputWords+part.target,part.values});
    }
    sources=bf16_gather::source_windows<SourceWindow>(std::move(copies),source_bytes(),kRegion);
  }
  size_t source_bytes() const {
    const auto values=view ? size_t(state_field_mapping::source(*view).root_values) : geometry.values;
    return (values/adam_layout::kChunk+(values%adam_layout::kChunk!=0))*kInputWords*2;
  }
  std::string view_key() const {
    if (!view) return {};
    const auto n=[](auto value){return std::to_string(value);};
    const auto* native=std::get_if<state_fields::Native>(&order);
    const auto& source=state_field_mapping::source(*view);
    std::string key="_v"+n(source.root_values)+"_o"+n(source.offset)+"_s"+n(source.strides[0])+"-"+n(source.strides[1])+"-"+
        n(source.strides[2])+"-"+n(source.strides[3])+"_q"+n(native?native->cin:0)+"-"+n(native?native->cout:0);
    if (const auto* phases=std::get_if<state_field_mapping::SpatialPhases>(&*view))
      key+="_p"+n(phases->height_factor)+"-"+n(phases->width_factor)+"-"+n(phases->channel_stride)+"-"+
          n(source.sizes[1])+"-"+n(source.sizes[2])+"-"+n(source.sizes[3]);
    if (const auto* windows=std::get_if<state_field_mapping::SpatialWindows>(&*view))
      key+="_k"+n(windows->kernel)+"-"+n(windows->stride)+"-"+n(windows->padding)+"-"+
          n(source.sizes[1])+"-"+n(source.sizes[2])+"-"+n(source.sizes[3]);
    return key;
  }
  parameter_pack::SourceView source_view(const Phase& phase) const {
    if (const auto* gather = std::get_if<Gather>(&phase)) return sources.at(gather->window).view;
    return {0, 32};
  }
  parameter_pack::SourceView target_view() const {
    return {first * kValues * 2, std::min(count * kValues, geometry.words - first * kValues) * 2};
  }
  std::vector<Phase> phases() const {
    std::vector<Phase> result{Initialize{}};
    for (size_t i = 0; i < sources.size(); ++i) result.emplace_back(Gather{i});
    result.emplace_back(Finish{});
    return result;
  }
  std::string phase_name(const Phase& phase) const {
    return std::holds_alternative<Initialize>(phase) ? "init" : std::holds_alternative<Gather>(phase) ? "gather" : "finish";
  }
  size_t phase_index(const Phase& phase) const {
    return std::holds_alternative<Gather>(phase) ? std::get<Gather>(phase).window : 0;
  }
  std::string key(const Phase& phase) const {
    const auto n = [](auto value) { return std::to_string(value); };
    return "rows_b" + n(geometry.batch) + "_c" + n(geometry.channels) + "_h" + n(geometry.height) + "_w" + n(geometry.width) +
           "_r" + n(geometry.read_rows) + "_f" + n(size_t(field)) + "_a" + n(order.index()) + "_i" + n(first) + "_n" + n(count) +
           view_key() + "_" + phase_name(phase) + n(phase_index(phase));
  }
  std::pair<std::string,std::string> stream(const Phase& phase) const {
    return reusable_stream(*this,phase,{count,target_view().bytes});
  }
  std::string args(const Phase& phase) const {
    const auto n = [](auto value) { return std::to_string(value); };
    std::string source;
    if (view) {
      const auto* native=std::get_if<state_fields::Native>(&order);
      const auto& read=state_field_mapping::source(*view);
      source=" --row-source-values "+n(read.root_values)+" --row-source-offset "+n(read.offset);
      for (size_t axis=0;axis<4;++axis) source+=" --row-source-stride"+n(axis)+" "+n(read.strides[axis]);
      source+=" --row-source-cin "+n(native?native->cin:0)+" --row-source-cout "+n(native?native->cout:0);
      if (const auto* phases=std::get_if<state_field_mapping::SpatialPhases>(&*view))
        source+=" --row-source-phase-y "+n(phases->height_factor)+" --row-source-phase-x "+n(phases->width_factor)+
            " --row-source-phase-channels "+n(phases->channel_stride)+" --row-source-channels "+n(read.sizes[1])+
            " --row-source-height "+n(read.sizes[2])+" --row-source-width "+n(read.sizes[3]);
      if (const auto* windows=std::get_if<state_field_mapping::SpatialWindows>(&*view))
        source+=" --row-source-kernel "+n(windows->kernel)+" --row-source-step "+n(windows->stride)+
            " --row-source-padding "+n(windows->padding)+" --row-source-channels "+n(read.sizes[1])+
            " --row-source-height "+n(read.sizes[2])+" --row-source-width "+n(read.sizes[3]);
    }
    return "--row-batch " + n(geometry.batch) + " --row-channels " + n(geometry.channels) + " --row-height " + n(geometry.height) +
           " --row-width " + n(geometry.width) + " --row-read-rows " + n(geometry.read_rows) + " --row-field " + n(size_t(field)) +
           " --row-state-order " + n(order.index()) + " --first " + n(first) + " --count " + n(count) +
           " --row-phase " + phase_name(phase) + " --row-window " + n(phase_index(phase)) + source;
  }
};
} // namespace state_rows
