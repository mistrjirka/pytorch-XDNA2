"""Program context retirement cannot invalidate active dispatch leases."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ProgramKernelTest(unittest.TestCase):
    def test_context_identity_leases_concurrency_and_failed_loads(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "program_kernel.h"
#include <atomic>
#include <cassert>
#include <future>
#include <vector>
struct ShimKernel {
  std::atomic<int>& live;
  explicit ShimKernel(std::atomic<int>& count) : live(count) { ++live; }
  ~ShimKernel() { --live; }
};
int main() {
  std::atomic<int> loads{0}, live{0};
  program_kernel::Cache cache([&](const program_kernel::Identity& key) {
    ++loads;
    if (key.image == "bad") throw std::runtime_error("unrelated load failure");
    if (key.image == "empty") return program_kernel::Lease{};
    return std::make_shared<ShimKernel>(live);
  });
  const auto key = program_kernel::Identity::compiled("image", "source", "request", "abi");
  auto lease = cache.acquire(key);
  assert(loads == 1 && live == 1 && cache.retire_idle() == 0);
  std::vector<std::future<program_kernel::Lease>> callers;
  for (int i = 0; i < 8; ++i) callers.push_back(std::async(std::launch::async, [&] { return cache.acquire(key); }));
  for (auto& caller : callers) assert(caller.get() == lease);
  assert(loads == 1 && cache.retire_idle() == 0);
  auto in_flight = lease;
  lease.reset();
  assert(cache.retire_idle() == 0 && live == 1);
  in_flight.reset();
  assert(cache.retire_idle() == 1 && live == 0);
  lease = cache.acquire(key);
  assert(loads == 2 && live == 1);
  using Identity = program_kernel::Identity;
  for (const auto& distinct : std::vector<Identity>{Identity::compiled("other", "source", "request", "abi"),
            Identity::compiled("image", "source2", "request", "abi"), Identity::compiled("image", "source", "request2", "abi"),
            Identity::compiled("image", "source", "request", "abi2"), Identity::compatibility("image")}) {
    auto other = cache.acquire(distinct);
    assert(other != lease);
    assert(cache.acquire(distinct) == other);
  }
  assert(cache.retire_idle() == 5 && live == 1);
  for (const char* path : {"bad", "empty"}) {
    const int before = loads;
    for (int attempt = 0; attempt < 2; ++attempt) {
      bool failed = false;
      try { cache.acquire(Identity::compiled(path, "source", "request", "abi")); }
      catch (const std::runtime_error&) { failed = true; }
      assert(failed && live == 1);
    }
    assert(loads == before + 2);
  }
  bool invalid = false;
  try { cache.acquire(Identity::compiled("image", "", "request", "abi")); }
  catch (const std::invalid_argument&) { invalid = true; }
  assert(invalid);
  lease.reset();
  assert(cache.retire_idle() == 1 && live == 0);
  // A full firmware (two contexts here): a load past it retires the idle ones
  // and retries; contexts in dispatch stay, and with none idle it fails.
  {
    std::atomic<int> held{0};
    program_kernel::Cache limited([&](const program_kernel::Identity&) {
      if (held >= 2) throw std::runtime_error("no free hardware context");
      return program_kernel::Lease(new ShimKernel(held));
    });
    auto busy = limited.acquire(Identity::compiled("a", "s", "r", "x"));
    limited.acquire(Identity::compiled("b", "s", "r", "x"));  // idle once returned
    auto third = limited.acquire(Identity::compiled("c", "s", "r", "x"));
    assert(third && held == 2 && limited.acquire(Identity::compiled("a", "s", "r", "x")) == busy);
    bool full = false;
    try { limited.acquire(Identity::compiled("d", "s", "r", "x")); }
    catch (const std::runtime_error&) { full = true; }
    assert(full && held == 2);
  }
  // A dispatch lease owns its context even after the cache itself is gone.
  program_kernel::Lease retained;
  {
    program_kernel::Cache temporary([&](const auto&) { return std::make_shared<ShimKernel>(live); });
    retained = temporary.acquire(key);
  }
  assert(live == 1);
  retained.reset();
  assert(live == 0);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "kernel.cpp", Path(folder) / "kernel"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
