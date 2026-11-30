#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace adam_layout {
// The existing adam.py state/packing ABI, independent of allocation or tensors.
constexpr int64_t kChunk = 1024, kInObj = 5 * kChunk, kOutObj = 3 * kChunk, kCores = 32, kRows = 4, kCols = 8;
constexpr int64_t kSlot = 10, kObj = 9216, kDxSpare = 2 * 2 * 3 + 1;

inline int64_t layout_product(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || (b && a > std::numeric_limits<int64_t>::max() / b))
    throw std::overflow_error("adam layout product overflow");
  return a * b;
}
inline int64_t layout_sum(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b)
    throw std::overflow_error("adam layout sum overflow");
  return a + b;
}
// The native controller queues depth-two finite slot rings. Each BD repeats
// at most 256 times, and the input also carries one scalar-parameter frame.
// Larger states use the existing windowed flat Adam engine and device packer.
constexpr int64_t kNativeMaxChunks = kCores * 512;
inline bool native_state_supported(int64_t cin,int64_t cout) {
  return cin>0 && cout>0 && cin%128==0 && cout%128==0 &&
      cout/128 <= (kNativeMaxChunks-1)/72/(cin/64);
}
inline int64_t state_chunks(int64_t cin, int64_t cout) {
  const int64_t real = layout_product(layout_product(cout / 128, cin / 64), 72);
  return layout_product(layout_sum(real, kCores) / kCores, kCores);
}
inline int64_t p_elems(int64_t cin, int64_t cout, bool f_s2, bool d_s2) {
  auto cd = [](int64_t a, int64_t b) { return a / b + (a % b != 0); };
  auto steps = [&](int64_t pairs, bool s2) {
    const int64_t taps = layout_product(2, cd(layout_product(3, pairs), kCols));
    return s2 ? taps : std::min(layout_product(18, cd(cd(pairs, kRows), kCols)), taps);
  };
  const int64_t per_col = std::max(steps(layout_product(cout / 128, cin / 64), f_s2),
                                   steps(layout_product(cin / 128, cout / 64), d_s2));
  return layout_sum(kRows * kInObj, layout_product(kCols * kRows * kOutObj, per_col));
}
inline int64_t s2_fwd_objects(int64_t nch, int64_t mode, const std::array<int64_t, 4>& taps) {
  const int64_t pro = (mode >> 1) & 1, bias = (mode >> 2) & 1;
  int64_t objects = 0;
  for (int ph = 0; ph < 4; ++ph)
    objects = layout_sum(objects, layout_product(layout_sum(nch, ph == 0 ? bias : 0), layout_sum(pro, taps[ph])));
  return objects;
}
inline int64_t s2_dx_base(int64_t channels, int64_t mode, int phase, const std::array<int64_t, 4>& taps) {
  if (phase < 0 || phase > 4 || mode <= 0) throw std::invalid_argument("invalid adam dX phase");
  int64_t objects = 0;
  for (int ph = 0; ph < phase; ++ph)
    objects = layout_sum(objects, layout_sum(layout_product(channels, layout_sum(1, taps[ph])), ph == 0 ? mode - 1 : 0));
  return objects;
}
struct StateLayout {
  int64_t cin, cout, chunks, f_obs, d_obs;
  int64_t f_s2, d_slot, d_s2;
  size_t state_bytes, parameter_bytes, forward_bytes, dx_bytes;
  std::string key, args;
};

// A missing runtime state is an initialization requirement, not missing work.
// Declare its storage and stream before allocating or changing packed weights.
inline StateLayout state_layout(int64_t cin, int64_t cout, int64_t f_s2, int64_t d_slot, int64_t d_s2,
                                const std::array<int64_t, 4>& taps) {
  if (cin <= 0 || cout <= 0 || cin % 128 || cout % 128 || (d_slot != 9 && d_slot != kSlot) || d_s2 < 0 ||
      (f_s2 != 0 && f_s2 != 1 && f_s2 != 3 && f_s2 != 5 && f_s2 != 7))
    throw std::invalid_argument("invalid adam state layout");
  int64_t count = 0;
  for (const auto n : taps) {
    if (n <= 0 || n > 9) throw std::invalid_argument("invalid adam stride-two taps");
    count += n;
  }
  if (count != 9) throw std::invalid_argument("adam stride-two phases must cover nine taps");
  const auto bytes = [](int64_t value) {
    if (uint64_t(value) > std::numeric_limits<size_t>::max()) throw std::overflow_error("adam byte extent overflow");
    return size_t(value);
  };
  StateLayout out{};
  out.cin = cin;
  out.cout = cout;
  out.f_s2 = f_s2;
  out.d_slot = d_slot;
  out.d_s2 = d_s2;
  out.chunks = state_chunks(cin, cout);
  out.f_obs = layout_sum(f_s2 ? s2_fwd_objects(cin / 64, f_s2, taps) : layout_product(kSlot, cin / 64), 2);
  out.d_obs = layout_sum(d_s2 ? s2_dx_base(cout / 64, d_s2, 4, taps) : layout_product(d_slot, cout / 64), kDxSpare);
  out.state_bytes = bytes(layout_product(out.chunks, kInObj * 2));
  out.parameter_bytes = bytes(layout_product(p_elems(cin, cout, f_s2, d_s2), 2));
  out.forward_bytes = bytes(layout_product(layout_product(cout / 128, out.f_obs), kObj));
  out.dx_bytes = bytes(layout_product(layout_product(cin / 128, out.d_obs), kObj));
  const auto n = [](int64_t value) { return std::to_string(value); };
  out.key = "n" + n(out.chunks) + "_i" + n(cin) + "_o" + n(cout) + "_f" + n(out.f_obs) + "_d" + n(out.d_obs) +
            (d_slot == kSlot ? "" : "_s" + n(d_slot)) + (f_s2 ? "_fs" + n(f_s2) : "") + (d_s2 ? "_ds" + n(d_s2) : "");
  out.args = "--chunks " + n(out.chunks) + " --cin " + n(cin) + " --cout " + n(cout) + " --f-obs " + n(out.f_obs) +
             " --d-obs " + n(out.d_obs) + " --d-slot " + n(d_slot) + " --f-s2 " + n(f_s2) + " --d-s2 " + n(d_s2);
  return out;
}
inline StateLayout initial_state_layout(int64_t cin, int64_t cout, const std::array<int64_t, 4>& taps) {
  return state_layout(cin, cout, 0, kSlot, 0, taps);
}
// A flat arena (adam.py with cin = cout = 0): the Adam stage only, chunk c
// holding values [1024 c, 1024 c + 1024) of its parameters in torch order;
// no weight objects, so F and D are placeholders (weight_update.py
// FLAT_PLACEHOLDER bytes) and P holds only the scalars' rows.
constexpr int64_t kFlatPlaceholder = 64;
inline int64_t flat_chunks(int64_t values) {
  if (values <= 0) throw std::invalid_argument("a flat adam arena needs values");
  return layout_product(layout_sum(layout_sum(values, kChunk - 1) / kChunk, kCores - 1) / kCores, kCores);
}
// One flat stream's chunks: the core and memory-tile state rings are one BD
// chain each, repeated at most 255 times (dma_program.configure), so a stream
// runs at most 255 rounds of kCores chunks plus the scalars' object.
constexpr int64_t kFlatMaxChunks = kCores * 255;
struct FlatWindow {
  int64_t first, chunks;
};
// A whole arena (a multiple of kCores chunks) as consecutive streams.
inline std::vector<FlatWindow> flat_windows(int64_t chunks) {
  if (chunks <= 0 || chunks % kCores) throw std::invalid_argument("invalid flat adam arena");
  std::vector<FlatWindow> out;
  for (int64_t first = 0; first < chunks; first += kFlatMaxChunks)
    out.push_back({first, std::min(kFlatMaxChunks, chunks - first)});
  return out;
}
inline StateLayout flat_layout(int64_t chunks) {
  if (chunks <= 0 || chunks % kCores) throw std::invalid_argument("invalid flat adam arena");
  StateLayout out{};
  out.chunks = chunks;
  out.d_slot = kSlot;
  out.state_bytes = size_t(layout_product(chunks, kInObj * 2));
  out.parameter_bytes = size_t(kRows * kInObj * 2);
  out.forward_bytes = out.dx_bytes = size_t(kFlatPlaceholder);
  const auto n = [](int64_t value) { return std::to_string(value); };
  out.key = "n" + n(chunks) + "_i0_o0_f0_d0";
  out.args = "--chunks " + n(chunks) + " --cin 0 --cout 0 --f-obs 0 --d-obs 0 --d-slot " + n(kSlot) + " --f-s2 0 --d-s2 0";
  return out;
}
}  // namespace adam_layout
