"""Compiler slots must use all CPUs by default and enforce one shared limit."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class IronBuildReportTest(unittest.TestCase):
    def test_default_and_shared_slots(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        report = native[native.index("struct IronBuildReport {"):native.index("\nIronBuildReport& iron_build_report()")]
        source = r'''
#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#define TORCH_CHECK(condition, ...) do { if (!(condition)) throw std::runtime_error("check failed"); } while (0)
namespace program_build { enum class Completion { Ready, Conflict, Failed }; }
''' + report + r'''
int main() {
  unsetenv("XDNA_BUILD_JOBS");
  const int cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  IronBuildReport defaults;
  assert(defaults.max_jobs() == cpus);
  // The former four-job cap must not leave available CPUs unused.
  for (int i = 0; i < cpus; ++i) defaults.acquire_slot();
  assert(defaults.running == cpus);
  for (int i = 0; i < cpus; ++i) defaults.release_slot();
  assert(defaults.running == 0);

  setenv("XDNA_BUILD_JOBS", "2", 1);
  IronBuildReport shared;
  assert(shared.max_jobs() == 2);
  shared.acquire_slot();
  shared.acquire_slot();
  std::promise<void> started, acquired;
  auto start = started.get_future(), ready = acquired.get_future();
  std::thread next_family([&] {
    started.set_value();
    shared.acquire_slot();
    acquired.set_value();
    shared.release_slot();
  });
  start.get();
  assert(ready.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout);
  shared.release_slot();
  assert(ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  next_family.join();
  shared.release_slot();
  assert(shared.running == 0);

  for (const char* invalid : {"0", "-1", "invalid"}) {
    setenv("XDNA_BUILD_JOBS", invalid, 1);
    IronBuildReport fallback;
    assert(fallback.max_jobs() == cpus);
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "build_report.cpp", Path(folder) / "build_report"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
