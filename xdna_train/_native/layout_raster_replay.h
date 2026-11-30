#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace layout_raster_replay {
using Fields = std::array<int64_t, 15>;
struct Entry { std::string offsets; Fields fields; };
struct Encoding { std::string key_suffix, argument; };

inline Encoding encode(const Fields& carrier, const std::vector<Entry>& entries) {
  const bool mixed = std::any_of(entries.begin(), entries.end(), [&](const Entry& entry) {
    return !std::equal(carrier.begin() + 5, carrier.begin() + 14, entry.fields.begin() + 5);
  });
  const auto count = std::to_string(entries.size());
  Encoding result{"_R" + count + (mixed ? "_M" : ""), count + ":"};
  bool first = true;
  for (const auto& entry : entries) {
    if (!first) {
      if (mixed) result.key_suffix += '-';
      result.argument += ';';
    }
    first = false;
    result.argument += entry.offsets;
    if (!mixed) continue;
    for (size_t i = 5; i < 14; ++i) {
      if (i != 5) result.key_suffix += '_';
      const auto value = std::to_string(entry.fields[i]);
      result.key_suffix += value;
      result.argument += ',' + value;
    }
  }
  return result;
}
}  // namespace layout_raster_replay
