#pragma once

#include "unary_export_packet.h"
#include <array>
#include <stdexcept>
#include <variant>
#include <vector>

namespace unary_parameters {
struct Copy {};
struct Tanh {};
struct Sigmoid {};
struct Lower { uint32_t bits; };
struct Upper { uint32_t bits; };
struct Between { uint32_t lower, upper; };
// An absent clamp bound is not an explicitly supplied infinity or NaN.
struct Clamp { std::variant<Lower, Upper, Between> bounds; };
// Backwards read the saved window: tanh / sigmoid their forward output, clamp
// its forward input. Inclusive bit 0 / 1: a gradient flows at the lower /
// upper bound itself (torch's clamp backward is inclusive).
struct TanhBackward {};
struct SigmoidBackward {};
struct ClampBackward { std::variant<Lower, Upper, Between> bounds; uint32_t inclusive = 3; };
struct Abs {};
struct Sgn {};
// Export one channel, summing the declared source range in FP32.
struct ChannelSum {};
struct LogSigmoid {};
struct LogSigmoidBuffer {};
struct LogSigmoidBackward {};
// Placement copies source bits into a destination range and zeroes all other
// lanes. Zero exports a separate initialization value without reading bits.
struct ChannelPlace { uint32_t destination; };
struct ChannelSpan { uint32_t next_channels; };
struct ChannelReplace { uint32_t destination, previous_channels; };
struct ChannelKeep { uint32_t previous_channels; };
struct ChannelZero {};
struct ConstantFill { uint16_t bits; };
enum class Outputs { Value, ValueAndBuffer };
inline size_t output_count(Outputs outputs) { return outputs == Outputs::ValueAndBuffer ? 2 : 1; }
using Operation = std::variant<Copy, Tanh, Sigmoid, Clamp, TanhBackward, SigmoidBackward, ClampBackward, Abs, Sgn, ChannelSum,
                               LogSigmoid, LogSigmoidBuffer, ChannelPlace, ChannelZero, ConstantFill, LogSigmoidBackward, ChannelSpan,
                               ChannelReplace, ChannelKeep>;
// Compiled operation bits (engine_catalogue.UNARY_OUTPUTS). Both log-sigmoid
// forward outputs share their arithmetic and compiled fragment.
inline constexpr unsigned kAllOperations = 4095;
struct Export { Operation operation; uint32_t first, channels; };

inline unary_export_packet::Record encode(const Export& value, unsigned width, unsigned mask) {
  using namespace unary_export_packet;
  const auto* span = std::get_if<ChannelSpan>(&value.operation);
  const auto* replace = std::get_if<ChannelReplace>(&value.operation);
  const auto* keep = std::get_if<ChannelKeep>(&value.operation);
  if ((width != 64 && width != 128) || mask > kAllOperations ||
      (keep ? width != 128 || value.first || value.channels : !value.channels) ||
      (replace && width != 128) ||
      value.first >= width || (span ? width != 128 || !span->next_channels || span->next_channels > 128 ||
          value.channels > 128 || value.first + value.channels <= 128 ||
          value.channels > 128 + span->next_channels - value.first : value.channels > width - value.first))
    throw std::invalid_argument("invalid unary export columns");
  Record result{Mode::Copy, value.first, value.channels, 0, 0, 0};
  unsigned required = 0;
  const auto bounds = [&](const std::variant<Lower, Upper, Between>& value) {
    if (const auto* lower = std::get_if<Lower>(&value)) { result.lower = lower->bits; result.present = 1; }
    else if (const auto* upper = std::get_if<Upper>(&value)) { result.upper = upper->bits; result.present = 2; }
    else {
      const auto between = std::get<Between>(value);
      result.lower = between.lower; result.upper = between.upper; result.present = 3;
    }
  };
  if (std::holds_alternative<Tanh>(value.operation)) { result.mode = Mode::Tanh; required = 1; }
  else if (std::holds_alternative<Sigmoid>(value.operation)) { result.mode = Mode::Sigmoid; required = 2; }
  else if (const auto* clamp = std::get_if<Clamp>(&value.operation)) {
    result.mode = Mode::Clamp; required = 4;
    bounds(clamp->bounds);
  } else if (std::holds_alternative<TanhBackward>(value.operation)) { result.mode = Mode::TanhBackward; required = 8; }
  else if (std::holds_alternative<SigmoidBackward>(value.operation)) { result.mode = Mode::SigmoidBackward; required = 16; }
  else if (const auto* clamp = std::get_if<ClampBackward>(&value.operation)) {
    if (clamp->inclusive > 3) throw std::invalid_argument("invalid clamp backward bounds");
    result.mode = Mode::ClampBackward; required = 32;
    bounds(clamp->bounds);
    result.present |= clamp->inclusive << 2;  // the kernel's present >> 2
  } else if (std::holds_alternative<Abs>(value.operation)) { result.mode = Mode::Abs; required = 64; }
  else if (std::holds_alternative<Sgn>(value.operation)) { result.mode = Mode::Sgn; required = 128; }
  else if (std::holds_alternative<ChannelSum>(value.operation)) { result.mode = Mode::ChannelSum; required = 256; }
  else if (std::holds_alternative<LogSigmoid>(value.operation)) { result.mode = Mode::LogSigmoid; required = 512; }
  else if (std::holds_alternative<LogSigmoidBuffer>(value.operation)) { result.mode = Mode::LogSigmoidBuffer; required = 512; }
  else if (std::holds_alternative<LogSigmoidBackward>(value.operation)) { result.mode = Mode::LogSigmoidBackward; required = 2048; }
  else if (span) { result.mode = Mode::ChannelSpan; result.lower = span->next_channels; required = 1024; }
  else if (replace) {
    if (!replace->previous_channels || replace->previous_channels > width ||
        replace->destination >= replace->previous_channels || value.channels > replace->previous_channels - replace->destination)
      throw std::invalid_argument("channel replacement exceeds its destination tile");
    result.mode = Mode::ChannelReplace; result.lower = replace->destination;
    result.upper = replace->previous_channels; required = 1024;
  } else if (keep) {
    if (!keep->previous_channels || keep->previous_channels > width)
      throw std::invalid_argument("channel keep exceeds its destination tile");
    result.mode = Mode::ChannelKeep; result.upper = keep->previous_channels; required = 1024;
  }
  else if (const auto* place = std::get_if<ChannelPlace>(&value.operation)) {
    if (place->destination >= width || value.channels > width - place->destination)
      throw std::invalid_argument("channel placement exceeds its destination tile");
    result.mode = Mode::ChannelPlace; result.lower = place->destination; required = 1024;
  } else if (std::holds_alternative<ChannelZero>(value.operation)) { result.mode = Mode::ChannelZero; required = 1024; }
  else if (const auto* fill = std::get_if<ConstantFill>(&value.operation)) {
    if (value.first) throw std::invalid_argument("constant fill has no source channel offset");
    result.mode = Mode::ConstantFill; result.lower = fill->bits; required = 1024;
  }
  if (required & ~mask) throw std::invalid_argument("unary export is absent from the compiled operation set");
  return result;
}

inline unsigned saved_windows(unary_export_packet::Mode mode) {
  using unary_export_packet::Mode;
  if (mode == Mode::LogSigmoidBackward) return 2;
  return mode == Mode::ChannelSpan || mode == Mode::ChannelReplace || mode == Mode::ChannelKeep ||
      mode == Mode::TanhBackward || mode == Mode::SigmoidBackward || mode == Mode::ClampBackward;
}

inline void write(uint32_t* object, size_t words, const unary_export_packet::TileShape& shape, unsigned mask,
                  const std::vector<Export>& exports) {
  using namespace unary_export_packet;
  const unsigned width = shape.columns;
  if (!object || words < object_words || exports.empty() || exports.size() > max_records ||
      (width != 64 && width != 128) || mask > kAllOperations || shape.group_rows < 64 || shape.group_rows % 64 ||
      !shape.core_scale || !shape.tiles_per_group || shape.half_rows % 64 ||
      (width == 64 ? !shape.half_rows : shape.half_rows != 0))
    throw std::invalid_argument("invalid unary export packet");
  const auto* a = object + header_word;
  const auto* b = object + half_words + header_word;
  if (a[0] < 3 || uint64_t(a[1]) < uint64_t(a[0]) * 3 || a[1] % a[0] ||
      a[2] < a[1] || a[2] % a[1] || a[4] > 64 || b[4] > 64 ||
      a[0] != b[0] || a[1] != b[1] || a[2] != b[2] || a[5] != b[5])
    throw std::invalid_argument("invalid unary export geometry");
  const uint32_t channels = width == 64 ? a[4] : a[4] + b[4];
  if (!channels) throw std::invalid_argument("unary export has no source channels");
  std::vector<Record> records;
  records.reserve(exports.size());
  unsigned saved = 0;
  for (const auto& value : exports) {
    records.push_back(encode(value, width, mask));
    const unsigned windows=saved_windows(records.back().mode);
    if (saved && windows && saved!=windows)
      throw std::invalid_argument("unary exports require incompatible saved windows");
    if (windows) saved=windows;
    const auto* span = std::get_if<ChannelSpan>(&value.operation);
    const uint32_t source_channels = channels + (span ? span->next_channels : 0);
    if ((span && channels != 128) || value.first >= source_channels || value.channels > source_channels - value.first)
      throw std::invalid_argument("unary export exceeds its logical source");
  }
  // Complete validation before touching the parameter object. Keep geometry,
  // legacy slope/equality fields and all unrelated object bytes unchanged.
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& r = records[i];
    const std::array<uint32_t, record_words> data{uint32_t(r.mode), r.first, r.channels, r.lower, r.upper, r.present};
    for (size_t j = 0; j < data.size(); ++j) object[records_word + i * record_words + j] = data[j];
  }
  for (size_t half = 0; half < 2; ++half) {
    object[half * half_words + header_word + 7] = tag;
    object[half * half_words + header_word + 8] = uint32_t(exports.size());
    object[saved_word + half * half_words] = saved;
    const std::array<uint32_t, 5> geometry{shape.columns, shape.group_rows, shape.half_rows,
                                           shape.core_scale, shape.tiles_per_group};
    for (size_t j = 0; j < geometry.size(); ++j) object[half * half_words + header_word + 9 + j] = geometry[j];
  }
}
}  // namespace unary_parameters
