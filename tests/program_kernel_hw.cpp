#include "program_kernel.h"
#include "instruction_binding.h"
#include "xrt_shim.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

static void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string(message) + ": " + shim_last_error());
}

int main(int argc, char** argv) {
  try {
    require(argc == 11, "expected image, stream, identities and five buffer sizes");
    std::unique_ptr<ShimDevice, decltype(&shim_device_close)> device(shim_device_open(0), shim_device_close);
    require(bool(device), "open device");
    int loads = 0;
    program_kernel::Cache cache([&](const program_kernel::Identity& identity) {
      auto* kernel = shim_kernel_load(device.get(), identity.image.c_str(), nullptr, QOS_PRIORITY_NONE);
      require(kernel, "load checked program");
      ++loads;
      return program_kernel::Lease(kernel, shim_kernel_close);
    });
    const auto identity = program_kernel::Identity::compiled(argv[1], argv[3], argv[4], argv[5]);
    auto lease = cache.acquire(identity);
    std::array<std::shared_ptr<ShimBo>, 5> buffers;
    std::array<size_t, 5> sizes;
    std::array<uint64_t, 5> addresses;
    for (size_t i = 0; i < buffers.size(); ++i) {
      sizes[i] = std::stoull(argv[6 + i]);
      require(sizes[i] > 0 && sizes[i] <= instruction_binding::kRegion, "bounded fold fixture buffer");
      const int group = shim_kernel_group_id(lease.get(), int(3 + i));
      require(group >= 0, "data argument group");
      buffers[i] = {shim_bo_alloc(device.get(), lease.get(), sizes[i], 2, group), shim_bo_free};
      require(bool(buffers[i]), "allocate persistent data buffer");
      addresses[i] = shim_bo_address(buffers[i].get());
    }
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    require(bool(input), "open checked stream");
    const auto bytes = size_t(input.tellg());
    require(bytes >= 16 && bytes <= (size_t(2) << 20) && bytes % 4 == 0, "bounded single-dispatch fold stream");
    std::vector<uint32_t> words(bytes / 4);
    input.seekg(0);
    input.read(reinterpret_cast<char*>(words.data()), std::streamsize(bytes));
    require(bool(input), "read checked stream");
    instruction_binding::relocate(words, addresses[0], [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
      require(argument < buffers.size(), "known data argument");
      require(argument == 0 || argument == 2 || argument == 4, "fold must not bind weights or epilogue input");
      // Fold has no numerical statistics. Its private argument-four region
      // one is backed by the same 128-byte marker BO as unused region zero.
      require(region == 0 || (argument == 4 && region == 1), "known buffer region");
      return addresses[argument];
    });
    const int group = shim_kernel_group_id(lease.get(), 1);
    require(group >= 0, "instruction argument group");
    std::shared_ptr<ShimBo> instruction(shim_bo_alloc(device.get(), lease.get(), bytes, 1, group), shim_bo_free);
    require(bool(instruction), "allocate persistent instruction buffer");
    require(shim_bo_write(instruction.get(), words.data(), bytes, 0) == 0 && shim_bo_sync_to_device(instruction.get()) == 0,
            "upload instructions once");
    auto put = [&](size_t index, uint8_t fill) {
      std::vector<uint8_t> data(sizes[index], fill);
      require(shim_bo_write(buffers[index].get(), data.data(), data.size(), 0) == 0 &&
                  shim_bo_sync_to_device(buffers[index].get()) == 0, "initialize data");
    };
    auto get = [&] {
      std::vector<uint8_t> data(sizes[2]);
      require(shim_bo_sync_from_device(buffers[2].get()) == 0 &&
                  shim_bo_read(buffers[2].get(), data.data(), data.size(), 0) == 0, "read device result");
      return data;
    };
    auto dispatch = [&] {
      ShimBo* base[5] = {buffers[0].get(), buffers[0].get(), buffers[0].get(), buffers[0].get(), buffers[0].get()};
      require(shim_run_kernel(lease.get(), 3, instruction.get(), words.size(), base, 5) == 0, "DMA-only stage");
    };
    for (uint8_t value : {uint8_t(0x42), uint8_t(0x37), uint8_t(0x19)}) {
      put(0, value);
      put(1, 0);
      put(2, 0xa5);
      put(3, 0);
      put(4, 0);
      std::vector<uint8_t> expected(sizes[2], 0xa5);
      for (size_t sample = 0; sample < 8; ++sample)
        for (size_t pixel = 0; pixel < 4; ++pixel) {
          const size_t offset = ((9 * sample + 4) * 512 + pixel * 128) * 2;
          require(offset + 256 <= expected.size(), "fold destination extent");
          std::fill_n(expected.begin() + offset, 256, value);
        }
      dispatch();
      require(get() == expected, "fold output before retirement");
      require(cache.retire_idle() == 0, "active lease must retain context");
      lease.reset();
      require(cache.retire_idle() == 1, "retire idle context");
      require(get() == expected, "device-written buffer survives context retirement");
      lease = cache.acquire(identity);
      for (size_t i = 0; i < addresses.size(); ++i)
        require(shim_bo_address(buffers[i].get()) == addresses[i], "persistent device address");
      // No instruction rewrite or data reinitialization after context reload.
      dispatch();
      require(get() == expected, "reuse persistent data and uploaded stream after reload");
    }
    require(loads == 4, "one initial context and three reloads");
    lease.reset();
    require(cache.retire_idle() == 1, "final idle context retirement");
    std::puts("OWNED CONTEXT LEASES, DEVICE DATA AND UPLOADED INSTRUCTIONS SURVIVE THREE RELOADS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
