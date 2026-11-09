"""Planned dW claims keep future and running jobs queued, not discarded."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DeferredBatchesTest(unittest.TestCase):
    def test_actual_claim_loop_keeps_unavailable_work(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        complete_begin = native.index("void complete_dw_batch(")
        complete = native[complete_begin:native.index("\n// Planned consumers", complete_begin)]
        begin = native.index("DwBatch claim_pending_dws(")
        end = native.index("\n// TODO(npu-dma): the first dW", begin)
        source = r'''
#include "deferred_batches.h"
#include <atomic>
#include <cassert>
#include <memory>
#include <mutex>
#include <vector>
#include <type_traits>
struct XdnaConv3x3wDwRuntime {};
struct Conv3x3wDwJob {};
uint64_t next_job=0;
struct DeferredHostJob {
  const uint64_t id=next_job++;
  enum class State {Pending,Running,Done,Dropped};
  State state = State::Pending;
  std::mutex m;
  bool claim() {
    std::lock_guard<std::mutex> lock(m);
    if (state != State::Pending) return false;
    state = State::Running;
    return true;
  }
  void complete_claimed(std::exception_ptr) {state=State::Done;}
};
struct PendingDw {
  std::weak_ptr<DeferredHostJob> job;
  XdnaConv3x3wDwRuntime* rt;
  std::shared_ptr<Conv3x3wDwJob> dw;
  std::optional<uint64_t> producer;
};
struct PendingDws {std::mutex m; std::vector<PendingDw> v;};
PendingDws& pending_dws(){static PendingDws value;return value;}
struct DwBatch {
  struct Item {std::shared_ptr<DeferredHostJob> job;PendingDw e;uint64_t off=0;};
  std::vector<Item> items;
};
std::atomic<uint64_t> g_planned_dw_claims{0};
''' + complete + native[begin:end] + r'''
int main(){
  XdnaConv3x3wDwRuntime rt, other;
  std::vector<std::shared_ptr<DeferredHostJob>> keep;
  auto add = [&](std::optional<uint64_t> origin, DeferredHostJob::State state,
                 XdnaConv3x3wDwRuntime* runtime){
    auto job=std::make_shared<DeferredHostJob>();job->state=state;keep.push_back(job);
    auto dw=std::make_shared<Conv3x3wDwJob>();
    pending_dws().v.push_back({job,runtime,dw,origin});return dw;
  };
  using State=DeferredHostJob::State;
  add(0,State::Pending,&rt);
  add(2,State::Running,&rt);
  auto future=add(4,State::Pending,&rt);
  add(99,State::Pending,&rt);
  add(std::nullopt,State::Pending,&rt);
  add(0,State::Done,&rt);
  add(0,State::Pending,&other);
  add(4,State::Done,&rt);
  add(4,State::Dropped,&rt);
  add(123,State::Pending,&rt);
  pending_dws().v.push_back({{},&rt,std::make_shared<Conv3x3wDwJob>(),0});
  const deferred_batches::Bound demand(deferred_batches::Demand({0,2,4},{0,2}), {keep[3]->id,keep[4]->id});
  auto selected=claim_pending_dws(&rt,nullptr,demand);
  assert(selected.items.size()==3 && g_planned_dw_claims==1);
  assert(pending_dws().v.size()==4);
  assert(keep[1]->state==State::Running && keep[2]->state==State::Pending);
  assert(keep[6]->state==State::Pending);
  // A direct reader already owns its job, even if outside this batch demand.
  assert(keep[2]->claim());
  auto own=claim_pending_dws(&rt,future.get(),demand);
  assert(own.items.size()==1 && !own.items[0].job && pending_dws().v.size()==3);
  const auto unbound=add(4,State::Pending,&rt);
  const deferred_batches::Bound reader_only(deferred_batches::Demand({},{}),{});
  auto unavailable=claim_pending_dws(&rt,nullptr,reader_only);
  assert(unavailable.items.empty() && pending_dws().v.size()==4);
  assert(keep.back()->claim());
  auto direct=claim_pending_dws(&rt,unbound.get(),reader_only);
  assert(direct.items.size()==1 && !direct.items[0].job && pending_dws().v.size()==3);
  assert(keep[9]->state==State::Pending); // Foreign unrequested work is still queued.
  const deferred_batches::Bound external(deferred_batches::Demand({},{}),{keep[9]->id});
  auto required=claim_pending_dws(&rt,nullptr,external);
  assert(required.items.size()==1 && required.items[0].job==keep[9] && pending_dws().v.size()==2);
  assert(keep[1]->state==State::Running && keep[6]->state==State::Pending);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "claims.cpp", Path(folder) / "claims"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
