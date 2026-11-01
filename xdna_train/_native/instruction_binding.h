#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace instruction_binding {
inline constexpr uint64_t kRegion = uint64_t(1) << 28;

// Resolve one argument region to its device address. Missing arguments stay
// unchanged. Existing streams use five pointers and virtual 256-MiB regions.
template <class Resolve>
void relocate(std::vector<uint32_t>& words, uint64_t base, Resolve resolve) {
  for (size_t i = 4; i + 11 < words.size();) {
    if ((words[i] & 0xff) != 0x81 || words[i + 1] != 48) { ++i; continue; }
    const uint64_t offset = uint64_t(words[i + 10]) | (uint64_t(words[i + 11]) << 32);
    if (auto address = resolve(words[i + 8], size_t(offset / kRegion))) {
      const uint64_t value = *address + offset % kRegion - base;
      words[i + 8] = 0;
      words[i + 10] = uint32_t(value);
      words[i + 11] = uint32_t(value >> 32);
    }
    i += 12;
  }
}
}  // namespace instruction_binding
