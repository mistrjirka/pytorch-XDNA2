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

#include "window_exports.h"
// The production packet writer for one stream: kind 0 wide conv / materialize,
// 1 narrow conv, 2 one-plane sum. records: (mode, first, count, lower, upper,
// present) per export, as unary_export_packet::Record.
extern "C" int window_exports_packet(uint32_t* object, int kind, unsigned mask, int64_t wp, int64_t height,
                                     int64_t total, uint32_t channels, const uint32_t* records, size_t count) {
  try {
    window_stream::Descriptor d;
    d.groups = 1; d.wp = wp; d.chunks = 1;
    d.narrow = kind == 1;
    if (kind == 2 || kind == 3) { d.add = 2; d.srcs = {{1, 64}, {1, 64}}; d.prologue = kind == 3; }
    d.exports = int64_t(count);
    d.tanh = mask & 1; d.sigmoid = mask & 2; d.clamp = mask & 4;
    std::vector<unary_parameters::Export> exports;
    for (size_t i = 0; i < count; ++i) {
      const uint32_t* r = records + 6 * i;
      unary_parameters::Operation op = unary_parameters::Copy{};
      if (r[0] == 1) op = unary_parameters::Tanh{};
      else if (r[0] == 2) op = unary_parameters::Sigmoid{};
      else if (r[0] == 3) {
        using namespace unary_parameters;
        op = Clamp{r[5] == 1 ? std::variant<Lower, Upper, Between>{Lower{r[3]}}
                   : r[5] == 2 ? std::variant<Lower, Upper, Between>{Upper{r[4]}}
                               : std::variant<Lower, Upper, Between>{Between{r[3], r[4]}}};
      }
      exports.push_back({op, r[1], r[2]});
    }
    window_exports::write_packet(object, d, {wp, height, total}, channels, exports);
    return int(count);
  } catch (...) { return -1; }
}
