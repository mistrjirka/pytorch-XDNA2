"""Submission phases abort before dispatch/publication when preparation fails."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ExecutionPipelineTest(unittest.TestCase):
    def test_phase_order_abort_and_dispatch_exception(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "execution_pipeline.h"
#include <cassert>
#include <stdexcept>
#include <vector>
struct Execution {
  std::vector<int> events;
  int failure = -1;
  bool throw_dispatch = false;
  bool step(int event) { events.push_back(event); return failure != event; }
  bool prepare_data() { return step(0); }
  void lower() { step(1); }
  bool load_programs() { return step(2); }
  bool run_prerequisites() { return step(3); }
  bool host_objects() { return step(4); }
  bool bind() { return step(5); }
  void dispatch() { step(6); if (throw_dispatch) throw std::runtime_error("dispatch failed"); }
  void results() { step(7); }
};
int main() {
  Execution good;
  assert(execution_pipeline::run(good));
  assert((good.events == std::vector<int>{0,1,2,3,4,5,6,7}));
  for (int failure : {0,2,3,4,5}) {
    Execution bad;
    bad.failure = failure;
    assert(!execution_pipeline::run(bad));
    assert(bad.events.size() == size_t(failure + 1));
    assert(bad.events.back() == failure);
    for (int event : bad.events) assert(event < 6);
  }
  Execution bad;
  bad.throw_dispatch = true;
  bool caught = false;
  try { execution_pipeline::run(bad); } catch (const std::runtime_error&) { caught = true; }
  assert(caught && bad.events.back() == 6 && bad.events.size() == 7);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "pipeline.cpp", Path(folder) / "pipeline"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
