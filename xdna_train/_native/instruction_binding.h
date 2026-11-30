#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace instruction_binding {
inline constexpr uint64_t kRegion = uint64_t(1) << 28;
inline constexpr uint32_t kPhysicalPorts = 5;
inline constexpr uint32_t kMaxWindowChannels = 4096;
inline constexpr uint32_t kWindowBlockChannels = 128;
inline constexpr uint32_t kWindowBlocks = kMaxWindowChannels / kWindowBlockChannels;
inline constexpr uint32_t kRegionsPerPort = (uint64_t(1) << 32) / kRegion;
inline constexpr uint32_t kWindowBanks = (kWindowBlocks + kRegionsPerPort - 1) / kRegionsPerPort;
// Source segments can be 64 channels. Their logical view count is
// independent of the number of block addresses in one I32 patch argument.
inline constexpr uint32_t kWindowLogicalViews = kMaxWindowChannels / 64;
// Keep original ports for constant operands and their ordinary subregions.
// A block-dependent operand gets logical ports (32 blocks / 16 I32
// regions), independently for each of the original 16 possible subregions.
// A replayed stream banks every block-varying port this way: block b's
// view j lives at logical (port, b, j). Admission is the real limit (a
// computed port inside the logical range); the 32-block window width is
// only the engine's usual maximum, not the bank's.
inline constexpr uint32_t kWindowLogicalPortEnd =
    kPhysicalPorts * (1 + kWindowLogicalViews * kWindowBanks);
// A multi-source non-replay stream may also reuse a shim BD. Give its
// regions synthetic ports so address-only refills fit the I32 offset.
// Bias scatter admits 65536 channels in units of 128 and four consumers.
// View 0 is staging; each (block, consumer) has its own physical view.
inline constexpr uint32_t kBiasScatterViews = 1 + (65536 / 128) * 4;
inline constexpr uint32_t kWidePhysicalPortEnd = kWindowLogicalPortEnd + kPhysicalPorts*kBiasScatterViews;

struct LogicalPatch { uint32_t port, offset; };
inline std::optional<std::pair<uint32_t,uint64_t>> wide_physical_patch(uint32_t port,uint64_t within) {
  if (port<kWindowLogicalPortEnd || port>=kWidePhysicalPortEnd) return std::nullopt;
  if (within>=kRegion) throw std::out_of_range("wide physical DMA patch exceeds one region");
  const auto packed=port-kWindowLogicalPortEnd;
  return std::pair{packed%kPhysicalPorts,uint64_t(packed/kPhysicalPorts)*kRegion+within};
}
inline LogicalPatch window_block_patch(uint32_t port, uint32_t block, uint32_t subregion, uint64_t within) {
  if (port >= kPhysicalPorts || subregion >= kWindowLogicalViews || within >= kRegion)
    throw std::out_of_range("window logical BO port is outside the admitted block or subregion");
  const uint32_t number = kPhysicalPorts * (1 + subregion*kWindowBanks + block/kRegionsPerPort) + port;
  constexpr auto base_views_end=kPhysicalPorts*(1+kRegionsPerPort*kWindowBanks);
  if (number >= kWindowLogicalPortEnd ||
      (subregion<kRegionsPerPort ? number>=base_views_end : block>=kWindowBlocks))
    throw std::out_of_range("window logical BO port exceeds the bank: too many blocks times views");
  return {number, uint32_t((block%kRegionsPerPort)*kRegion + within)};
}

inline uint64_t checked_bo_offset(uint64_t view, uint64_t patch, uint64_t bytes, bool i32 = true) {
  if ((i32 && patch > std::numeric_limits<uint32_t>::max()) || view >= bytes || patch >= bytes-view)
    throw std::out_of_range("DMA patch is outside the declared BO or its I32 offset");
  return view + patch;
}

template <class Visit>
void visit_patches(const std::vector<uint32_t>& words, Visit visit) {
  for (size_t i = 4; i + 11 < words.size();) {
    if ((words[i] & 0xff) != 0x81 || words[i + 1] != 48) { ++i; continue; }
    const uint64_t offset = uint64_t(words[i + 10]) | (uint64_t(words[i + 11]) << 32);
    visit(i, words[i + 8], offset);
    i += 12;
  }
}

// Resolve one argument region to its device address. Missing arguments stay
// unchanged. Existing streams use five pointers and virtual 256-MiB regions.
template <class Resolve>
void relocate_offsets(std::vector<uint32_t>& words, uint64_t base, Resolve resolve) {
  visit_patches(words, [&](size_t i, uint32_t argument, uint64_t offset) {
    if (auto address = resolve(argument, offset)) {
      const uint64_t value = *address - base;
      words[i + 8] = 0;
      words[i + 10] = uint32_t(value);
      words[i + 11] = uint32_t(value >> 32);
    }
  });
}

// Compatibility adapter for callers that bind bare 256-MiB region bases.
template <class Resolve>
void relocate(std::vector<uint32_t>& words, uint64_t base, Resolve resolve) {
  relocate_offsets(words, base, [&](uint32_t argument, uint64_t offset) -> std::optional<uint64_t> {
    if (auto address = resolve(argument, size_t(offset / kRegion))) return *address + offset % kRegion;
    return std::nullopt;
  });
}
}  // namespace instruction_binding
