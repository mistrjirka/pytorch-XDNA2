#include "instruction_binding.h"
#include <algorithm>
#include <stdexcept>

extern "C" int tagged_legacy_relocate(uint32_t* data, size_t count, uint64_t base,
                                      const uint64_t* targets, unsigned saved_count,
                                      unsigned reductions) {
  try {
    if (!data || !targets || count < 4 || count > (1U << 19) || saved_count > 2 || reductions > 1)
      throw std::invalid_argument("invalid legacy fixture contract");
    std::vector<uint32_t> words(data, data + count);
    bool used[10]{};
    int patches = 0;
    instruction_binding::relocate(words, base, [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
      if (argument >= 5 || region >= 2 || !targets[2 * argument + region])
        throw std::invalid_argument("unexpected legacy DMA target");
      used[2 * argument + region] = true;
      ++patches;
      return targets[2 * argument + region];
    });
    if (!used[0] || !used[2] || !used[4] || !used[9] ||
        (saved_count && !used[6]) || (saved_count == 2 && !used[7]) || (reductions && !used[8]))
      throw std::invalid_argument("missing legacy DMA target");
    std::copy(words.begin(), words.end(), data);
    return patches;
  } catch (...) { return -1; }
}
