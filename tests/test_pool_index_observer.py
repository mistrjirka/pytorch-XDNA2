"""Exercise the actual observer job and host-read fence without Torch/XDNA."""
from pathlib import Path
import subprocess
import tempfile
import unittest

NATIVE = Path(__file__).resolve().parents[1] / 'xdna_train/_native'


class PoolIndexObserverTest(unittest.TestCase):
    def test_device_owner_reads_do_not_run_decoder(self):
        native=(NATIVE/'torch_xdna_device.cpp').read_text()
        start=native.index('struct DeferredHostJob {')
        end=native.index('class DeferredJobLauncher {',start)
        wait=native[native.index('void wait_pending_host_write('):native.index('// A deferred dX fills')]
        for file, borrower in [('chain_executor.inc','pool_index_of(planned_tensor(pool->indices))'),
                               ('max_pool_stripe_execution.inc','saved_indices=index_owner(*i,op)'),
                               ('tiled_pool_execution.inc','completed_indices(')]:
            text=(NATIVE/file).read_text()
            self.assertIn('auto job',text)
            self.assertIn('pool_index_host_observer(',text)
            self.assertIn(borrower,text)
        self.assertIn('tiled_pool_exec::completed_indices(*index)',(NATIVE/'tiled_pool_backward_execution.inc').read_text())
        code=r'''
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include "deferred_jobs.h"
struct LazyInside {};
std::atomic<uint64_t> g_deferred_job_ids{0};
struct XdnaAllocation {std::mutex pending_mutex; std::shared_ptr<struct DeferredHostJob> pending_host_write;};
void async_dw_epoch_end(){assert(false);}
''' + native[start:end] + wait + r'''
struct IndexOwner : deferred_jobs::DeviceValue {
  bool retain_after_host_read() const noexcept override {return true;}
};
int main(){
  XdnaAllocation allocation;
  auto owner=std::make_shared<IndexOwner>();
  for (int step=0;step<2;++step) {
    int decoded=0;
    auto job=pool_index_host_observer([&]{++decoded;});
    allocation.pending_host_write=job;
    job->value=owner;
    {std::lock_guard<std::mutex> read(job->m);
     assert(job->value==owner && job->state==DeferredHostJob::State::Pending);}
    assert(decoded==0 && g_pool_index_host_decodes==0 && !job->consumed);
    assert(job->release()==nullptr && decoded==0 && g_pool_index_host_decodes==0);
  }
  int decoded=0;
  auto job=pool_index_host_observer([&]{++decoded;});
  allocation.pending_host_write=job;
  job->value=owner;
  wait_pending_host_write(&allocation);
  wait_pending_host_write(&allocation);
  assert(decoded==1 && g_pool_index_host_decodes==1 && job->value==owner);
}
'''
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/'observer.cpp'
            src.write_text(code)
            out=src.with_suffix('')
            subprocess.run(['c++','-std=c++17','-O1','-pthread','-I',str(NATIVE),str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True)
