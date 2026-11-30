#include "output_storage.h"
#include "unary_parameters.h"
#include "instruction_binding.h"
#include <algorithm>
#include <string>

namespace { thread_local std::string error; }
extern "C" const char* unary_export_error() { return error.c_str(); }
extern "C" uint64_t unary_export_region_bytes() { return instruction_binding::kRegion; }

extern "C" int unary_export_encode(uint32_t* object, size_t words, const uint32_t* geometry, unsigned mask,
                                     const uint32_t* data, size_t count) {
  try {
    using namespace unary_parameters;
    if (!geometry || !data || !count || count > unary_export_packet::max_records)
      throw std::invalid_argument("invalid fixture export list");
    std::vector<Export> exports;
    for (size_t i = 0; i < count; ++i) {
      const auto* r = data + 6 * i;
      Operation operation;
      switch (r[0]) {
        case 0: operation = Copy{}; break;
        case 1: operation = Tanh{}; break;
        case 2: operation = Sigmoid{}; break;
        case 3:
          if (r[5] == 1) operation = Clamp{Lower{r[3]}};
          else if (r[5] == 2) operation = Clamp{Upper{r[4]}};
          else if (r[5] == 3) operation = Clamp{Between{r[3], r[4]}};
          else throw std::invalid_argument("invalid clamp bound presence");
          break;
        case 12:
          if (r[4] || r[5]) throw std::invalid_argument("invalid channel placement fields");
          operation = ChannelPlace{r[3]}; break;
        case 13:
          if (r[3] || r[4] || r[5]) throw std::invalid_argument("invalid channel zero fields");
          operation = ChannelZero{}; break;
        case 14:
          if (r[3] > UINT16_MAX || r[4] || r[5]) throw std::invalid_argument("invalid constant fill fields");
          operation = ConstantFill{uint16_t(r[3])}; break;
        case 16:
          if (r[4] || r[5]) throw std::invalid_argument("invalid channel span fields");
          operation = ChannelSpan{r[3]}; break;
        case 17:
          if (r[5]) throw std::invalid_argument("invalid channel replacement fields");
          operation = ChannelReplace{r[3],r[4]}; break;
        case 18:
          if (r[3] || r[5]) throw std::invalid_argument("invalid channel keep fields");
          operation = ChannelKeep{r[4]}; break;
        default: throw std::invalid_argument("unknown fixture export operation");
      }
      exports.push_back({std::move(operation), r[1], r[2]});
    }
    const unary_export_packet::TileShape shape{geometry[0], geometry[1], geometry[2], geometry[3], geometry[4]};
    unary_parameters::write(object, words, shape, mask, exports);
    return int(count);
  } catch (const std::exception& e) { error = e.what(); return -1; }
}

// The caller declares the full producer span. Partial-worker fixtures keep
// uncomputed parts as canaries rather than publish them as computed rows.
extern "C" int unary_export_storage(int64_t wp, int64_t rows, int64_t stride,
    int64_t allocated_rows, int64_t written_rows, int outputs, uint64_t* values) {
  try {
    if (outputs < 1 || outputs > 4 || allocated_rows < written_rows || wp <= 0 || wp == INT64_MAX)
      throw std::invalid_argument("invalid export fixture geometry");
    const auto extent = window_inputs::rows_bytes(allocated_rows, stride);
    const auto lead = window_inputs::rows_bytes(wp + 1, stride);
    const auto written = window_inputs::rows_bytes(written_rows, stride);
    if (!extent || !lead || !written || *extent > SIZE_MAX - *lead || *written > SIZE_MAX - *lead)
      throw std::invalid_argument("invalid export fixture byte span");
    const size_t bytes = *extent + *lead;
    const auto storage = window_inputs::output_rows(wp, rows, stride, int64_t(bytes / 2), bytes);
    if (!storage) throw std::invalid_argument("invalid export row storage");
    const auto output = window_inputs::output_buffer(*storage, 1, bytes, *lead, *lead + *written);
    if (!output) throw std::invalid_argument("invalid export output span");
    const output_storage::Plan plan(*output, std::vector<window_inputs::OutputBuffer>(size_t(outputs - 1), *output));
    values[0] = plan.bytes(); values[1] = bytes; values[2] = uint64_t(stride);
    values[3] = *lead; values[4] = *lead + *written; values[5] = uint64_t(outputs);
    for (int i = 0; i < outputs; ++i) {
      const auto& region = i == 0 ? plan.first() : plan.additional().at(size_t(i - 1));
      const auto [head, tail] = region.clear_ranges(0);
      const uint64_t record[] = {region.offset, region.output.rows.bytes, head.offset, head.bytes, tail.offset, tail.bytes};
      std::copy(std::begin(record), std::end(record), values + 6 + 6 * i);
    }
    return 6 + 6 * outputs;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}

extern "C" int unary_export_relocate(uint32_t* data, size_t count, uint64_t base,
    uint64_t input, uint64_t parameters, uint64_t markers, const uint64_t* destinations, size_t regions) {
  try {
    if (count < 4 || count > (1U << 19) || regions < 2 || regions > 8 || !destinations)
      throw std::invalid_argument("invalid export instruction contract");
    std::vector<uint32_t> words(data, data + count);
    std::vector<bool> used(regions);
    int patches = 0;
    instruction_binding::relocate(words, base, [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
      ++patches;
      if (argument == 0 && region == 0) return input;
      if (argument == 1 && region == 0) return parameters;
      if (argument == 2 && region < regions) { used[region] = true; return destinations[region]; }
      if (argument == 4 && region == 0 && markers) return markers;
      throw std::invalid_argument("unexpected export DMA target");
    });
    if (patches < int(regions + 2) || std::find(used.begin(), used.end(), false) != used.end())
      throw std::invalid_argument("missing export DMA targets");
    std::copy(words.begin(), words.end(), data);
    return patches;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
