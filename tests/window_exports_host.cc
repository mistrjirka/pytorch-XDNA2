// Relocate a production window stream's DMA addresses onto separate buffers.
// targets[4 * argument + region] is the buffer of that 256 MiB region of the
// five-pointer ABI (x, b, c, xe, s), or 0 when the stream must not touch it.
// Every declared target must be used, so a missing export region fails here
// rather than on the device.
#include "instruction_binding.h"
#include <algorithm>
#include <stdexcept>

extern "C" int window_exports_relocate(uint32_t* data, size_t count, uint64_t base, const uint64_t* targets) {
  try {
    if (!data || !targets || count < 4 || count > (1U << 19)) throw std::invalid_argument("invalid stream");
    std::vector<uint32_t> words(data, data + count);
    bool used[20]{};
    int patches = 0;
    instruction_binding::relocate(words, base, [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
      if (argument >= 5 || region >= 4 || !targets[4 * argument + region])
        throw std::invalid_argument("unexpected stream DMA target");
      used[4 * argument + region] = true;
      ++patches;
      return targets[4 * argument + region];
    });
    for (size_t i = 0; i < 20; ++i)
      if (targets[i] && !used[i]) throw std::invalid_argument("declared stream target is never addressed");
    std::copy(words.begin(), words.end(), data);
    return patches;
  } catch (...) { return -1; }
}
