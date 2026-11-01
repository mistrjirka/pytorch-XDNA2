"""The real launcher selects complete producer sets without owning idle jobs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DeferredLauncherTest(unittest.TestCase):
    def test_actual_launcher_scope_and_pending_lifetime(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        begin = native.index("class DeferredJobLauncher {")
        end = native.index("\n// When to start the deferred dWs early.", begin)
        source = r'''
#include "deferred_jobs.h"
#include "deferred_batches.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
struct DeferredHostJob {
  deferred_jobs::Inputs inputs;
  std::function<void()> fn;
  std::atomic<bool> claimed{false};
  bool claim(){return !claimed.exchange(true);}
  void run_claimed(){fn();fn=nullptr;}
};
''' + native[begin:end] + r'''
int main(){
  using namespace std::chrono_literals;
  using namespace deferred_jobs;
  auto& launcher=DeferredJobLauncher::instance();
  auto task=[&](Inputs inputs){
    auto signal=std::make_shared<std::promise<void>>();
    auto future=signal->get_future();
    auto job=std::make_shared<DeferredHostJob>();
    job->inputs=std::move(inputs);job->fn=[signal]{signal->set_value();};
    launcher.add(job);
    return std::pair{std::move(job),std::move(future)};
  };
  auto [first,first_done]=task(Known{{{10,0}}});
  auto [later,later_done]=task(Known{{{11,2}}});
  auto [both,both_done]=task(Known{{{10,0},{11,2}}});
  auto [foreign,foreign_done]=task(Known{{{12,99}}});
  auto [opaque,opaque_done]=task(Opaque{});
  auto [empty,empty_done]=task(Known{});
  auto [unplanned,unplanned_done]=task(Known{{{13,std::nullopt}}});
  auto unused=task(Known{{{14,0}}});
  std::weak_ptr<DeferredHostJob> weak=unused.first;
  unused.first.reset();
  assert(weak.expired());
  const deferred_batches::Demand early({0,2},{0});
  launcher.kick(&early);
  assert(first_done.wait_for(2s)==std::future_status::ready);
  assert(later_done.wait_for(0s)==std::future_status::timeout);
  assert(both_done.wait_for(0s)==std::future_status::timeout);
  assert(foreign_done.wait_for(0s)==std::future_status::timeout);
  assert(opaque_done.wait_for(0s)==std::future_status::timeout);
  assert(empty_done.wait_for(0s)==std::future_status::timeout);
  assert(unplanned_done.wait_for(0s)==std::future_status::timeout);
  assert(launcher.started_by_thread()==1);
  const deferred_batches::Demand late({0,2},{0,2});
  launcher.kick(&late);
  assert(later_done.wait_for(2s)==std::future_status::ready && both_done.wait_for(2s)==std::future_status::ready);
  assert(foreign_done.wait_for(0s)==std::future_status::timeout && launcher.started_by_thread()==3);
  launcher.kick();
  assert(foreign_done.wait_for(2s)==std::future_status::ready && opaque_done.wait_for(2s)==std::future_status::ready);
  assert(empty_done.wait_for(2s)==std::future_status::ready && unplanned_done.wait_for(2s)==std::future_status::ready);
  assert(launcher.started_by_thread()==7 && launcher.kicks()==3);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "launcher.cpp", Path(folder) / "launcher"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
