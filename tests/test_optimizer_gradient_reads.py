"""Saved G survives a later optimizer repack before any batch claims."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerGradientReadsTest(unittest.TestCase):
    def test_actual_gradient_preparation_and_job_lifecycle(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("struct DeferredHostJob {")
        job = native[start:native.index("// Runs registered DeferredHostJobs", start)]
        def balanced(name):
            start = native.index(name)
            depth, i = 0, native.index('{\n', start)
            for j in range(i, len(native)):
                if native[j] == '{': depth += 1
                elif native[j] == '}':
                    depth -= 1
                    if not depth: return native[start:j + 1]
            raise ValueError('unbalanced braces for ' + name)
        preserve = balanced('void preserve_state_gradient(')
        prepare = balanced('bool prepare_state_gradient(')
        source = r'''
#include "optimizer_execution.h"
#include "allocation_version.h"
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
std::atomic<uint64_t> g_deferred_job_ids{0};
struct LazyInside {};
''' + job + r'''
struct RawDwDeviceValue : deferred_jobs::DeviceValue {
  std::shared_ptr<DeferredHostJob> computation;
  explicit RawDwDeviceValue(std::shared_ptr<DeferredHostJob> job):computation(std::move(job)){}
};
struct Allocation {std::shared_ptr<const allocation_version::Identity> identity;uint64_t epoch=7;};
namespace at {struct Tensor {Allocation* allocation;};}
Allocation* allocation_from_tensor(const at::Tensor& tensor){return tensor.allocation;}
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp,Allocation& allocation){
  return allocation_version::matches(stamp,allocation.identity,allocation.epoch);
}
struct Param {
  std::shared_ptr<DeferredHostJob> g_job,g_read;
  std::optional<allocation_version::Stamp> gradient;
};
bool claimed=false,read_failure=false;
int actual_reads=0;
void ensure_host_current(const at::Tensor&){assert(!claimed);++actual_reads;}
''' + preserve + prepare + r'''
int main(){
  const auto identity=std::make_shared<const allocation_version::Identity>();
  Allocation old{identity},replaced{std::make_shared<const allocation_version::Identity>()};
  const optimizer_execution::Gradient external{0,{1,{0}},optimizer_execution::ExternalGradient{}};
  for(int mode=0;mode<9;++mode){
    claimed=false;actual_reads=0;read_failure=false;
    int G=17,saved=-1,base_runs=0,fills=0;
    Param q;
    q.gradient.emplace(identity,7);
    auto base=std::make_shared<DeferredHostJob>([&]{assert(!claimed);++base_runs;});
    base->inputs=deferred_jobs::Known{{{base->id,0}}};
    q.g_job=base;
    q.g_read=std::make_shared<DeferredHostJob>([&,base]{
      assert(!claimed);base->run_or_wait();if(read_failure)throw std::runtime_error("saved G read");saved=G;++fills;
    },base->inputs);
    at::Tensor gradient{&old};
    auto request=external;
    if(mode==0){q.g_job.reset();base->run_or_wait();} // Last update consumed G, saved tensor remains unread.
    if(mode==1)gradient.allocation=&replaced;       // Equal epoch, different allocation.
    if(mode==2)request.source=optimizer_execution::ValueGradient{0};
    if(mode==3)request.source=optimizer_execution::DwGradient{1};
    if(mode==4){q.g_job.reset();q.g_read->run_or_wait();}
    if(mode==5){q.g_job.reset();q.g_read->release();}
    if(mode==6)q.gradient.reset(); // Unknown versions never authorize direct G.
    if(mode==7)request.source=optimizer_execution::DwGradient{0};
    if(mode==8){q.g_job.reset();read_failure=true;}
    bool direct=false,failed=false;
    try{direct=prepare_state_gradient(q,gradient,request);}catch(const std::runtime_error&){failed=true;}
    assert(failed==(mode==8));
    if(failed){assert(actual_reads==0 && G==17 && saved==-1);continue;}
    assert(direct==(mode==7));
    if(direct){assert(saved==-1 && base_runs==0 && actual_reads==0 && fills==0);continue;}
    assert(actual_reads==1);
    claimed=true;G=99; // Simulate the later pack only after input preparation.
    assert(saved==(mode==5?-1:17));
    assert(fills==(mode==5?0:1) && base_runs==(mode==5?0:1));
    q.g_read->run_or_wait();assert(fills==(mode==5?0:1)); // Done/dropped jobs never refill from new G.
  }
  // Native snapshots finish only computation. A later genuine read uses old immutable G.
  for(bool fail:{false,true}){
    claimed=false;actual_reads=0;
    int G=17,saved=-1,computations=0,fills=0;
    Param q;
    auto base=std::make_shared<DeferredHostJob>([&]{
      assert(!claimed);++computations;if(fail)throw std::runtime_error("snapshot failed");
    });
    q.g_read=std::make_shared<DeferredHostJob>([&,base]{base->run_or_wait();saved=17;++fills;});
    q.g_read->value=std::make_shared<const RawDwDeviceValue>(base);
    bool rejected=false;
    try{prepare_state_gradient(q,at::Tensor{&old},external);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected==fail && computations==1 && fills==0 && saved==-1 && G==17);
    if(fail){assert(actual_reads==0);continue;}
    assert(actual_reads==1 && q.g_read->state==DeferredHostJob::State::Pending);
    claimed=true;G=99;
    q.g_read->run_or_wait();assert(saved==17 && fills==1 && computations==1);
  }
  Param fresh;at::Tensor gradient{&old};claimed=false;actual_reads=0;
  assert(!prepare_state_gradient(fresh,gradient,external) && actual_reads==1);
  actual_reads=0;
  auto device_input=std::make_shared<const RawDwDeviceValue>(std::make_shared<DeferredHostJob>([]{}));
  assert(!prepare_state_gradient(fresh,gradient,external,device_input) && actual_reads==0);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "gradient_reads.cpp", Path(folder) / "gradient_reads"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-fno-pie", "-no-pie",
                                    "-pthread", "-I", str(root / "xdna_train/_native"), str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
