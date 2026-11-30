"""Run the production pending-host job and its typed borrow, without Torch/XRT."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_attached_dense_values_do_not_run_host_observer():
    native = ROOT / 'xdna_train/_native'
    source = (native / 'torch_xdna_device.cpp').read_text()
    start = source.index('struct DeferredHostJob {')
    job = source[start:source.index('\n};', start) + 3]
    (start, end) = (source.index('void wait_pending_host_write(XdnaAllocation* allocation) {'),
                    source.index('// A deferred dX fills'))
    reader = source[start:end]
    program = r'''
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include "deferred_jobs.h"
std::atomic<uint64_t> g_deferred_job_ids{0};
struct LazyInside {};
''' + job + r'''
struct XdnaAllocation {
  std::mutex pending_mutex;
  std::shared_ptr<DeferredHostJob> pending_host_write;
};
void async_dw_epoch_end() { assert(false); }
''' + reader + r'''
template<int id> struct Attached : deferred_jobs::DeviceValue {
  bool retain_after_host_read() const noexcept override { return true; }
};
template<int id> void check() {
  unsigned materializations=0;
  XdnaAllocation a;
  std::shared_ptr<DeferredHostJob> job=std::make_shared<DeferredHostJob>([&]{ ++materializations; },deferred_jobs::Known{});
  job->ends_dw_epoch=false;
  job->value=std::make_shared<Attached<id>>();
  a.pending_host_write=job;
  auto valid=[](auto&){ return true; };
  for (int i=0;i<5;++i) assert(job->borrow_device_value<Attached<id>>(valid));
  assert(!job->borrow_device_value<Attached<1-id>>(valid));
  assert(!job->borrow_device_value<Attached<id>>([](auto&){return false;}));
  assert(materializations==0 && !job->consumed && job->state==DeferredHostJob::State::Pending);
  wait_pending_host_write(&a);
  wait_pending_host_write(&a);
  assert(materializations==1 && job->consumed && job->state==DeferredHostJob::State::Done);
  assert(job->borrow_device_value<Attached<id>>(valid));
  auto unobserved=std::make_shared<DeferredHostJob>([&]{++materializations;});
  assert(!unobserved->release() && materializations==1);
}
int main() { check<0>(); check<1>(); }
'''
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'job.cpp'
        src.write_text(program)
        exe = src.with_suffix('')
        subprocess.run(['c++', '-std=c++20', '-pthread', f'-I{native}', str(src), '-o', str(exe)], check=True, timeout=30)
        subprocess.run([str(exe)], check=True, timeout=5)
