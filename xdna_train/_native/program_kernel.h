#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

struct ShimKernel;

namespace program_kernel {

// Compatibility images have no cold-result identity yet. Keep that migration
// state explicit instead of inventing source/request/static-ABI values.
struct Compatibility {
  bool operator<(const Compatibility&) const { return false; }
  bool operator==(const Compatibility&) const { return true; }
};
struct Compiled {
  std::string source, request, abi;
  bool operator<(const Compiled& other) const {
    return std::tie(source, request, abi) < std::tie(other.source, other.request, other.abi);
  }
  bool operator==(const Compiled& other) const {
    return std::tie(source, request, abi) == std::tie(other.source, other.request, other.abi);
  }
};
struct Identity {
  std::string image;
  std::variant<Compatibility, Compiled> contract;
  static Identity compiled(std::string image, std::string source, std::string request, std::string abi) {
    return {std::move(image), Compiled{std::move(source), std::move(request), std::move(abi)}};
  }
  static Identity compatibility(std::string image) { return {std::move(image), Compatibility{}}; }
  bool operator<(const Identity& other) const {
    return std::tie(image, contract) < std::tie(other.image, other.contract);
  }
  bool operator==(const Identity& other) const {
    return std::tie(image, contract) == std::tie(other.image, other.contract);
  }
};
using Lease = std::shared_ptr<ShimKernel>;

// XRT's C shim currently exposes the exception text, not an errno. Restrict
// this to the observed ioctl and stage; all other load errors stay ordinary.
inline bool instruction_pressure(const std::string& stage, const std::string& error) {
  return stage == "hw_context" && error.find("DRM_IOCTL_AMDXDNA_CREATE_BO IOCTL failed (err=-11):") != std::string::npos;
}
struct InstructionPressure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Callers retain a lease through dispatch completion. The cache alone owns
// idle contexts, so retiring idle entries cannot close an in-flight kernel.
class Cache {
 public:
  using Load = std::function<Lease(const Identity&)>;

  Lease acquire(const Identity& identity) {
    const auto* compiled = std::get_if<Compiled>(&identity.contract);
    if (identity.image.empty() || (compiled && (compiled->source.empty() || compiled->request.empty() || compiled->abi.empty())))
      throw std::invalid_argument("program kernel needs image and its complete contract identity");
    std::lock_guard<std::mutex> lock(mutex_);
    const auto known = kernels_.find(identity);
    if (known != kernels_.end()) {
      known->second.last_used = ++clock_;
      return known->second.kernel;
    }
    // Strix's 17f0_10 driver advertises 16 hardware context slots
    // (linux/drivers/accel/amdxdna/npu4_regs.c). U-Net twice hit firmware
    // pressure attempting a new load with 15 cached contexts. Retain at most
    // 15 when possible, leaving room for clients outside this cache. This is
    // a retention policy, not a guarantee about column or firmware capacity.
    while (kernels_.size() >= kRetentionLimit && retire_one_idle_locked()) {}
    Lease kernel;
    try {
      kernel = load_(identity);
    } catch (const std::exception& first) {
      const bool debug = std::getenv("XDNA_LAZY_GRAPH_DEBUG") != nullptr;
      if (debug) {
        size_t leased = 0;
        for (const auto& entry : kernels_) if (entry.second.kernel.use_count() > 1) ++leased;
        std::fprintf(stderr, "program context load first failure image=%s cached=%zu leased=%zu: %s\n",
                     identity.image.c_str(), kernels_.size(), leased, first.what());
      }
      // The firmware holds a bounded number of hardware contexts (CREATE_HWCTX
      // fails with EINVAL past it: a step of many selected programs). Idle
      // ones reload on their next use, a context switch they cost anyway.
      // TODO: the partition should count contexts as a resource (plan B5);
      // revisit when one step needs more programs than the firmware holds.
      const size_t retired = retire_idle_locked();
      if (debug) std::fprintf(stderr, "program context load retired=%zu retry=%s\n", retired, retired ? "yes" : "no");
      if (!retired) {
        if (!dynamic_cast<const InstructionPressure*>(&first)) throw;
        kernel = retry_instruction_pressure(identity, std::current_exception());
      } else {
        try {
          kernel = load_(identity);
          if (debug) std::fprintf(stderr, "program context load retry=%s image=%s\n",
                                  kernel ? "success" : "empty", identity.image.c_str());
        } catch (const std::exception& second) {
          if (debug) std::fprintf(stderr, "program context load retry failure image=%s: %s\n",
                                  identity.image.c_str(), second.what());
          if (!dynamic_cast<const InstructionPressure*>(&second)) throw;
          kernel = retry_instruction_pressure(identity, std::current_exception());
        }
      }
    }
    if (!kernel) throw std::runtime_error("program kernel loader returned an empty context");
    kernels_.emplace(identity, Entry{kernel, ++clock_});
    return kernel;
  }

  size_t retire_idle() {
    std::lock_guard<std::mutex> lock(mutex_);
    return retire_idle_locked();
  }

  explicit Cache(Load load, std::function<bool()> evict_instruction = {})
      : load_(std::move(load)), evict_instruction_(std::move(evict_instruction)) {
    if (!load_) throw std::invalid_argument("program kernel cache needs a loader");
  }
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

 private:
  Lease retry_instruction_pressure(const Identity& identity, std::exception_ptr failure) {
    // Each retry must first release a completed instruction record. Bound
    // attempts even if another thread continually populates idle records.
    constexpr size_t max_evictions = 64;
    const bool debug = std::getenv("XDNA_LAZY_GRAPH_DEBUG") != nullptr;
    size_t evicted = 0;
    for (; evicted < max_evictions; ++evicted) {
      if (!evict_instruction_ || !evict_instruction_()) break;
      try {
        auto result = load_(identity);
        if (debug) std::fprintf(stderr, "program context instruction pressure evicted=%zu retry=%s image=%s\n",
                                evicted + 1, result ? "success" : "empty", identity.image.c_str());
        return result;
      } catch (const InstructionPressure&) {
        failure = std::current_exception();
      }
    }
    if (debug) std::fprintf(stderr, "program context instruction pressure evicted=%zu retry=failed image=%s\n",
                            evicted, identity.image.c_str());
    std::rethrow_exception(failure);
  }
  bool retire_one_idle_locked() {
    auto oldest = kernels_.end();
    for (auto it = kernels_.begin(); it != kernels_.end(); ++it) {
      if (it->second.kernel.use_count() != 1) continue;
      if (oldest == kernels_.end() || it->second.last_used < oldest->second.last_used) oldest = it;
    }
    if (oldest == kernels_.end()) return false;
    kernels_.erase(oldest);
    return true;
  }

  size_t retire_idle_locked() {
    size_t retired = 0;
    for (auto it = kernels_.begin(); it != kernels_.end();) {
      if (it->second.kernel.use_count() != 1) { ++it; continue; }
      it = kernels_.erase(it);
      ++retired;
    }
    return retired;
  }

  struct Entry { Lease kernel; std::uint64_t last_used; };
  static constexpr size_t kRetentionLimit = 15;
  Load load_;
  std::function<bool()> evict_instruction_;
  std::mutex mutex_;
  std::uint64_t clock_ = 0;
  std::map<Identity, Entry> kernels_;
};

}  // namespace program_kernel
