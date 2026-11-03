"""Captured and single-op planning share retained, policy-bound metadata."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StepPlanCacheTest(unittest.TestCase):
    def test_actual_cache_reuse_revision_pressure_and_execution_ownership(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("std::atomic<uint64_t> g_step_plan_cache_hits")
        cache = native[start:native.index("StepPlanCache& step_plan_cache()", start)]
        source = r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
namespace step_plan {
using Graph=std::string;
struct Plan {std::string graph;uint64_t build;};
uint64_t builds=0;
std::string structure_key(const Graph& graph){return graph;}
Plan plan_step(const Graph& graph){if(graph=="fail")throw std::runtime_error("planner failure");return {graph,++builds};}
}
namespace chain_exec { struct StepSelection {}; }
struct ReplayArena {std::atomic<int> active{0};};
''' + cache + r'''
int main(){
  using step_plan::builds;
  std::shared_ptr<const step_plan::Plan> saved;
  {
    StepPlanCache c;
    auto& a=c.get("A");saved=a.plan;
    assert(saved->graph=="A" && builds==1 && !a.arena && a.flushes==0);
    assert(c.get("A").plan==saved && builds==1 && g_step_plan_cache_hits==1 && g_step_plan_cache_misses==1);
    // A selected flush owns its arena before activation outside the cache lock.
    auto flush=std::make_shared<ReplayArena>();std::weak_ptr<ReplayArena> weak=flush;
    a.arena=flush;
    for(size_t i=0;i<c.kPlans+2;++i)c.get("other"+std::to_string(i));
    assert(c.entries.size()==c.kPlans && !weak.expired() && saved->graph=="A");
    flush.reset();assert(weak.expired()); // Metadata does not retain any arena.
    assert(c.get("A").plan!=saved && saved->build==1);
    // Invalid publication/build work must not evict valid cache entries.
    const auto size=c.entries.size(),before=builds;
    bool failed=false;try{c.get("fail");}catch(const std::runtime_error&){failed=true;}
    assert(failed && c.entries.size()==size && builds==before);
    const auto current=c.get("A").plan;
    c.invalidate();assert(c.get("A").plan!=current && current->graph=="A");
    auto& active=c.get("active");active.arena=std::make_shared<ReplayArena>();active.arena->active=1;
    const auto running=active.plan;auto arena=active.arena;
    c.invalidate(); // Configuration publication cannot destroy an old execution.
    for(size_t i=0;i<c.kPlans+2;++i)c.get("new"+std::to_string(i));
    bool retained=false;for(const auto& [key,entry]:c.entries)if(entry.plan==running)retained=true;
    assert(retained && arena->active==1);
  }
  assert(saved->graph=="A" && saved->build==1);saved.reset();
  {
    StepPlanCache c;
    for(size_t i=0;i<c.kPlans;++i){auto& e=c.get(std::to_string(i));e.arena=std::make_shared<ReplayArena>();e.arena->active=1;}
    c.get("overflow");assert(c.entries.size()==c.kPlans+1); // Never evict an active arena to meet the soft limit.
  }
  {
    StepPlanCache c;const auto before=builds;
    std::vector<std::shared_ptr<const step_plan::Plan>> plans(8);
    std::vector<std::thread> threads;
    for(size_t i=0;i<plans.size();++i)threads.emplace_back([&,i]{std::lock_guard<std::mutex> lock(c.mutex);plans[i]=c.get("shared").plan;});
    for(auto& thread:threads)thread.join();
    assert(builds==before+1);for(const auto& plan:plans)assert(plan==plans[0]);
    assert(!c.get("shared").arena && c.get("shared").flushes==0);
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "cache.cpp", Path(folder) / "cache"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
