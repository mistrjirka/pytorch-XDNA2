"""Only the observed load pressure can reclaim completed instruction records."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ProgramLoadPressureTest(unittest.TestCase):
    def test_classification_retry_bounds_and_leases(self):
        source = r'''
#include "program_kernel.h"
#include <cassert>
#include <string>
struct ShimKernel {};
using namespace program_kernel;
int main() {
  const std::string bo="DRM_IOCTL_AMDXDNA_CREATE_BO IOCTL failed (err=-11): Resource temporarily unavailable";
  assert(instruction_pressure("hw_context",bo));
  assert(!instruction_pressure("kernel",bo));
  assert(!instruction_pressure("hw_context","DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-11): nope"));
  assert(!instruction_pressure("hw_context","DRM_IOCTL_AMDXDNA_CREATE_BO IOCTL failed (err=-22): nope"));
  const auto id=Identity::compatibility("target");
  {
    int attempts=0, evictions=0;
    Cache c([&](const auto&) -> Lease {
      if (++attempts<=3) throw InstructionPressure("bo pressure");
      return std::make_shared<ShimKernel>();
    },[&]{++evictions; return true;});
    assert(c.acquire(id)); assert(attempts==4 && evictions==3);
  }
  {
    int attempts=0,evictions=0;
    Cache c([&](const auto& key) -> Lease {
      if(key.image=="idle") return std::make_shared<ShimKernel>();
      if(++attempts<=2) throw InstructionPressure("pressure");
      return std::make_shared<ShimKernel>();
    },[&]{++evictions;return true;});
    c.acquire(Identity::compatibility("idle"));
    assert(c.acquire(id)); assert(attempts==3 && evictions==1);
  }
  {
    int attempts=0,evictions=0;
    Cache c([&](const auto&) -> Lease {++attempts;throw InstructionPressure("last pressure");},
            [&]{++evictions;return false;});
    try {c.acquire(id);assert(false);} catch(const InstructionPressure& e) {assert(std::string(e.what())=="last pressure");}
    assert(attempts==1 && evictions==1);
  }
  {
    int attempts=0,evictions=0;
    Cache c([&](const auto&) -> Lease {++attempts;throw InstructionPressure("bounded pressure");},
            [&]{++evictions;return true;});
    try {c.acquire(id);assert(false);} catch(const InstructionPressure& e) {assert(std::string(e.what())=="bounded pressure");}
    assert(attempts==65 && evictions==64);
  }
  {
    int attempts=0,evictions=0;
    Cache c([&](const auto& key) -> Lease {
      if(key.image=="held" || key.image=="idle") return std::make_shared<ShimKernel>();
      ++attempts;throw std::runtime_error("unrelated");
    },[&]{++evictions;return true;});
    auto held=c.acquire(Identity::compatibility("held"));
    c.acquire(Identity::compatibility("idle"));
    try {c.acquire(id);assert(false);} catch(const std::runtime_error& e) {assert(std::string(e.what())=="unrelated");}
    assert(attempts==2 && evictions==0 && c.retire_idle()==0 && held);
  }
  {
    int attempts=0,evictions=0;
    Cache c([&](const auto& key) -> Lease {
      if(key.image=="idle")return std::make_shared<ShimKernel>();
      if(++attempts==1)throw InstructionPressure("first");
      throw std::runtime_error("different failure");
    },[&]{++evictions;return true;});
    c.acquire(Identity::compatibility("idle"));
    try {c.acquire(id);assert(false);} catch(const std::runtime_error& e) {assert(std::string(e.what())=="different failure");}
    assert(attempts==2 && evictions==0);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'test.cpp'
            exe = Path(directory) / 'test'
            cpp.write_text(source)
            subprocess.run(['c++', '-std=c++17', '-pthread', '-I', str(ROOT / 'xdna_train/_native'),
                            str(cpp), '-o', str(exe)], check=True, capture_output=True, text=True)
            subprocess.run([str(exe)], check=True, capture_output=True, text=True)

    def test_submit_guards_before_acquire_and_replay_exclusion(self):
        chain = (ROOT / 'xdna_train/_native/chain_executor.inc').read_text()
        submit = chain[chain.index('void submit(ChainProgram& prog, std::span'):]
        self.assertLess(submit.index('} submitting(&prog);'), submit.index('program_contexts().acquire'))
        native = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        self.assertIn('instruction_cache::evict_completed(candidates, g_replay_instr)', native)
        self.assertIn('if (p == g_submitting) continue;', native)


if __name__ == '__main__':
    unittest.main()
