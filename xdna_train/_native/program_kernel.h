#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

struct ShimKernel;

namespace program_kernel {

struct Identity {
  std::string image, source, request, abi;
  bool operator<(const Identity& other) const {
    return std::tie(image, source, request, abi) < std::tie(other.image, other.source, other.request, other.abi);
  }
};
using Lease = std::shared_ptr<ShimKernel>;

// Callers retain a lease through dispatch completion. The cache alone owns
// idle contexts, so retiring idle entries cannot close an in-flight kernel.
class Cache {
 public:
  using Load = std::function<Lease(const Identity&)>;

  Lease acquire(const Identity& identity) {
    if (identity.image.empty() || identity.source.empty() || identity.request.empty() || identity.abi.empty())
      throw std::invalid_argument("program kernel needs image, source, request and static ABI identity");
    std::lock_guard<std::mutex> lock(mutex_);
    const auto known = kernels_.find(identity);
    if (known != kernels_.end()) return known->second;
    auto kernel = load_(identity);
    if (!kernel) throw std::runtime_error("program kernel loader returned an empty context");
    kernels_.emplace(identity, kernel);
    return kernel;
  }

  size_t retire_idle() {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t retired = 0;
    for (auto it = kernels_.begin(); it != kernels_.end();) {
      if (it->second.use_count() != 1) { ++it; continue; }
      it = kernels_.erase(it);
      ++retired;
    }
    return retired;
  }

  explicit Cache(Load load) : load_(std::move(load)) {
    if (!load_) throw std::invalid_argument("program kernel cache needs a loader");
  }
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

 private:
  Load load_;
  std::mutex mutex_;
  std::map<Identity, Lease> kernels_;
};

}  // namespace program_kernel
