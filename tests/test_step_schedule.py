"""One whole-step kernel list must keep every declaration in timeline order."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StepScheduleTest(unittest.TestCase):
    def test_deferred_work_joins_its_consumer(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "step_schedule.h"
#include <cassert>
using namespace step_schedule;
program_stream::ScheduledKernel kernel(const std::string& name){return {{"p",{name}}};}
std::string names(const Kernels& kernels){std::string s;for(const auto& k:kernels)s+=*k.needs.capabilities.begin()+" ";return s;}
int main(){
  // Node 0 runs a submission and registers dW. Node 2 is the optimizer.
  const auto consumed=execution_pipeline::timeline(3,{0},{});
  Declarations d;
  d.submissions.insert({0,{kernel("fwd")}});d.submissions.insert({0,{kernel("bwd")}});
  d.producers[0]={kernel("dw0")};d.producers[1]={kernel("dw1")};d.optimizers[2]={kernel("adam")};
  assert(names(compose(consumed,d))=="fwd bwd dw0 dw1 adam ");
  // An empty optimizer selection still owns the batch before it.
  d.optimizers[2]={};assert(names(compose(consumed,d))=="fwd bwd dw0 dw1 ");
  // A batch start runs deferred work before later submissions.
  d.optimizers.clear();d.submissions.insert({2,{kernel("next")}});
  const auto batched=execution_pipeline::timeline(3,{0,2},{{1,"dw"}});
  assert(names(compose(batched,d))=="fwd bwd dw0 dw1 next ");
  // Offsets locate each submission inside the composed list, past drained dW.
  Positions at;compose(batched,d,&at);assert((at.submissions==std::vector<size_t>{0,1,4}));
  assert(at.producers.at(0)==2&&at.producers.at(1)==3);
  Declarations tailed;tailed.producers[0]={kernel("dw")};tailed.optimizers[1]={kernel("adam0"),kernel("adam1")};
  Positions tail_at;compose(execution_pipeline::timeline(2,{},{}),tailed,&tail_at);
  assert(tail_at.producers.at(0)==0&&tail_at.optimizers.at(1)==1);
  // A producer after the optimizer is not consumed by it, and is never dropped.
  Declarations tail;tail.optimizers[0]={kernel("adam")};tail.producers[0]={kernel("late")};
  assert(names(compose(execution_pipeline::timeline(1,{},{}),tail))=="adam late ");
  assert(compose(execution_pipeline::timeline(2,{},{}),{}).empty());
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "schedule.cpp", Path(folder) / "schedule"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
