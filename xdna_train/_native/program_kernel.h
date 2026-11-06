#pragma once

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
    if (known != kernels_.end()) return known->second;
    Lease kernel;
    try {
      kernel = load_(identity);
    } catch (const std::exception&) {
      // The firmware holds a bounded number of hardware contexts (CREATE_HWCTX
      // fails with EINVAL past it: a step of many selected programs). Idle
      // ones reload on their next use, a context switch they cost anyway.
      // TODO: the partition should count contexts as a resource (plan B5);
      // revisit when one step needs more programs than the firmware holds.
      if (!retire_idle_locked()) throw;
      kernel = load_(identity);
    }
    if (!kernel) throw std::runtime_error("program kernel loader returned an empty context");
    kernels_.emplace(identity, kernel);
    return kernel;
  }

  size_t retire_idle() {
    std::lock_guard<std::mutex> lock(mutex_);
    return retire_idle_locked();
  }

  explicit Cache(Load load) : load_(std::move(load)) {
    if (!load_) throw std::invalid_argument("program kernel cache needs a loader");
  }
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

 private:
  size_t retire_idle_locked() {
    size_t retired = 0;
    for (auto it = kernels_.begin(); it != kernels_.end();) {
      if (it->second.use_count() != 1) { ++it; continue; }
      it = kernels_.erase(it);
      ++retired;
    }
    return retired;
  }

  Load load_;
  std::mutex mutex_;
  std::map<Identity, Lease> kernels_;
};

}  // namespace program_kernel
