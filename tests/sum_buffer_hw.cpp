#include "instruction_binding.h"
#include "xrt_shim.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t kBatch = 40, kHeight = 36, kWidth = 36, kChannels = 128;
constexpr size_t kPaddedWidth = kWidth + 2, kMargin = kPaddedWidth + 1;
constexpr size_t kRows = 15 * 4096 + 198 + kMargin, kBytes = kRows * kChannels * 2;
constexpr size_t kObjectBytes = 9216;
struct Mismatches {
  size_t count = 0, element = 0;
  uint16_t expected = 0, actual = 0;
};

Mismatches check_sum_rows(const std::vector<uint16_t>& rows) {
  Mismatches result;
  for (size_t b = 0; b < kBatch; ++b)
    for (size_t y = 0; y < kHeight; ++y)
      for (size_t x = 0; x < kWidth; ++x)
        for (size_t c = 0; c < kChannels; ++c) {
          const size_t at = (((b * (kHeight + 2) + y + 1) * kPaddedWidth + x + 1) * kChannels + c);
          const uint16_t expected = c < 64 ? 0x40a0 : 0x4140;  // 2 + 3 = 5, 5 + 7 = 12
          if (rows[at] != expected) {
            if (!result.count) result = {0, at, expected, rows[at]};
            ++result.count;
          }
        }
  return result;
}

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string(message) + ": " + shim_last_error());
}

std::vector<uint32_t> read_stream(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(bool(file), "open prebuilt sum stream");
  const auto size = file.tellg();
  require(size >= 16 && size <= (1 << 20) && size % 4 == 0, "bounded aligned sum stream");
  std::vector<uint32_t> words(size_t(size) / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(words.data()), size);
  require(bool(file) && words[3] == size_t(size), "read sum stream header");
  return words;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "expected image and prebuilt sum stream");
    std::unique_ptr<ShimDevice, decltype(&shim_device_close)> device(shim_device_open(0), shim_device_close);
    require(bool(device), "open device");
    std::unique_ptr<ShimKernel, decltype(&shim_kernel_close)> kernel(
        shim_kernel_load(device.get(), argv[1], nullptr, QOS_PRIORITY_NONE), shim_kernel_close);
    require(bool(kernel), "load sum image");
    using Bo = std::shared_ptr<ShimBo>;
    auto allocate = [&](size_t bytes, int flag, int argument) {
      const int group = shim_kernel_group_id(kernel.get(), argument);
      require(group >= 0, "buffer argument group");
      Bo bo(shim_bo_alloc(device.get(), kernel.get(), bytes, flag, group), shim_bo_free);
      require(bool(bo), "allocate buffer");
      return bo;
    };
    auto upload = [&](const Bo& bo, const void* data, size_t bytes) {
      require(shim_bo_write(bo.get(), data, bytes, 0) == 0 && shim_bo_sync_to_device(bo.get()) == 0, "upload fixture");
    };
    std::vector<uint16_t> ones(kBytes / 2);
    for (size_t b = 0; b < kBatch; ++b)
      for (size_t y = 0; y < kHeight; ++y)
        for (size_t x = 0; x < kWidth; ++x) {
          const size_t at = ((b * (kHeight + 2) + y + 1) * kPaddedWidth + x + 1) * kChannels;
          std::fill_n(ones.begin() + at, kChannels, uint16_t(0x3f80));
        }
    const std::array<uint16_t, 4> scales{0x4000, 0x4040, 0x40a0, 0x40e0};  // 2, 3, 5, 7
    std::vector<uint8_t> coefficients(4 * kObjectBytes);
    for (size_t object = 0; object < scales.size(); ++object) {
      auto* data = coefficients.data() + object * kObjectBytes;
      for (size_t lane = 0; lane < 512; ++lane) std::memcpy(data + 2 * lane, &scales[object], 2);
      const int32_t header[8] = {int32_t(kPaddedWidth), int32_t((kHeight + 2) * kPaddedWidth),
                                int32_t(kBatch * (kHeight + 2) * kPaddedWidth), 0x3f800000, 1, 0, 0, 0};
      std::memcpy(data + 3072, header, sizeof header);
    }
    const auto g = allocate(kBytes, 2, 3), z = allocate(kBytes, 2, 3);
    const auto b = allocate(coefficients.size(), 2, 4), marker = allocate(128, 2, 3);
    upload(g, ones.data(), kBytes);
    upload(z, ones.data(), kBytes);
    upload(b, coefficients.data(), coefficients.size());
    const std::array<uint8_t, 128> zero{};
    upload(marker, zero.data(), zero.size());
    const std::array<Bo, 2> outputs{allocate(kBytes, 2, 5), allocate(kBytes, 2, 5)};
    const auto original = read_stream(argv[2]);
    const uint64_t base = shim_bo_address(g.get());
    std::vector<uint32_t> words;
    for (const auto& output : outputs) {
      auto part = original;
      instruction_binding::relocate(part, base, [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
        if (argument == 0 && region < 2) return shim_bo_address(region ? z.get() : g.get());
        if (argument == 1 && region == 0) return shim_bo_address(b.get());
        if (argument == 2 && region == 0) return shim_bo_address(output.get()) + kMargin * kChannels * 2;
        if (argument == 4 && region == 1) return shim_bo_address(marker.get());
        throw std::runtime_error("unexpected sum buffer binding");
      });
      if (words.empty()) words = std::move(part);
      else {
        words[2] += part[2];
        words[3] += part[3] - 16;
        words.insert(words.end(), part.begin() + 4, part.end());
      }
    }
    require(words.size() * 4 <= (2 << 20), "bounded joined instruction stream");
    const auto instruction = allocate(words.size() * 4, 1, 1);
    upload(instruction, words.data(), words.size() * 4);
    ShimBo* arguments[5] = {g.get(), g.get(), g.get(), g.get(), g.get()};
    for (int replay = 0; replay < 3; ++replay) {
      std::vector<uint16_t> poison(ones.size(), uint16_t(0x19 + replay));
      for (const auto& output : outputs) upload(output, poison.data(), kBytes);
      require(shim_run_kernel(kernel.get(), 3, instruction.get(), words.size(), arguments, 5) == 0, "joined sum dispatch");
      for (size_t stage = 0; stage < outputs.size(); ++stage) {
        std::vector<uint16_t> actual(ones.size());
        require(shim_bo_sync_from_device(outputs[stage].get()) == 0 &&
                    shim_bo_read(outputs[stage].get(), actual.data(), kBytes, 0) == 0, "read sum output");
        const auto bad = check_sum_rows(actual);
        std::printf("sum replay%d stage%zu mismatches=%zu\n", replay + 1, stage + 1, bad.count);
        if (bad.count) {
          std::fprintf(stderr, "first element%zu expected0x%04x actual0x%04x\n", bad.element, bad.expected, bad.actual);
          return 1;
        }
      }
    }
    // DMA owns the next B slot while the prologue transforms its A window.
    // A preserving store beyond A can restore the old scale of another chunk.
    for (const auto& input : {g, z}) {
      std::vector<uint16_t> actual(ones.size());
      require(shim_bo_sync_from_device(input.get()) == 0 && shim_bo_read(input.get(), actual.data(), kBytes, 0) == 0 &&
                  actual == ones, "sum inputs stay immutable");
    }
    std::vector<uint8_t> actual(coefficients.size());
    require(shim_bo_sync_from_device(b.get()) == 0 && shim_bo_read(b.get(), actual.data(), actual.size(), 0) == 0 &&
                actual == coefficients, "DDR coefficients stay immutable");
    std::puts("COEFFICIENT SLOT OWNERSHIP OK");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
