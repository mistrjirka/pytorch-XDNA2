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
using Operation = std::variant<Copy, Tanh, Sigmoid, Clamp>;
struct Export { Operation operation; uint32_t first, channels; };

inline unary_export_packet::Record encode(const Export& value, unsigned width, unsigned mask) {
  using namespace unary_export_packet;
  if ((width != 64 && width != 128) || mask > 7 || !value.channels ||
      value.first >= width || value.channels > width - value.first)
    throw std::invalid_argument("invalid unary export columns");
  Record result{Mode::Copy, value.first, value.channels, 0, 0, 0};
  unsigned required = 0;
  if (std::holds_alternative<Tanh>(value.operation)) { result.mode = Mode::Tanh; required = 1; }
  else if (std::holds_alternative<Sigmoid>(value.operation)) { result.mode = Mode::Sigmoid; required = 2; }
  else if (const auto* clamp = std::get_if<Clamp>(&value.operation)) {
    result.mode = Mode::Clamp; required = 4;
    if (const auto* lower = std::get_if<Lower>(&clamp->bounds)) { result.lower = lower->bits; result.present = 1; }
    else if (const auto* upper = std::get_if<Upper>(&clamp->bounds)) { result.upper = upper->bits; result.present = 2; }
    else {
      const auto bounds = std::get<Between>(clamp->bounds);
      result.lower = bounds.lower; result.upper = bounds.upper; result.present = 3;
    }
  }
  if (required & ~mask) throw std::invalid_argument("unary export is absent from the compiled operation set");
  return result;
}

inline void write(uint32_t* object, size_t words, const unary_export_packet::TileShape& shape, unsigned mask,
                  const std::vector<Export>& exports) {
  using namespace unary_export_packet;
  const unsigned width = shape.columns;
  if (!object || words < object_words || exports.empty() || exports.size() > max_records ||
      (width != 64 && width != 128) || mask > 7 || shape.group_rows < 64 || shape.group_rows % 64 ||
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
  for (const auto& value : exports) {
    records.push_back(encode(value, width, mask));
    if (value.first >= channels || value.channels > channels - value.first)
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
    const std::array<uint32_t, 5> geometry{shape.columns, shape.group_rows, shape.half_rows,
                                           shape.core_scale, shape.tiles_per_group};
    for (size_t j = 0; j < geometry.size(); ++j) object[half * half_words + header_word + 9 + j] = geometry[j];
  }
}
}  // namespace unary_parameters
