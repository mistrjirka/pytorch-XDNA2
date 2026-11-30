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
        arena_start = native.index("struct ReplayArena {")
        arena = native[arena_start:native.index("thread_local ReplayArena*", arena_start)]
        planner = (root / "xdna_train/_native/step_planner.inc").read_text()
        begin = planner.index("std::string structure_key(")
        key = planner[begin:planner.index("}  // namespace step_plan", begin)]
        source = r'''
#include "row_initialization.h"
#include <cstdio>
#include <functional>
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
using step_graph::Value;
struct Graph:step_graph::Graph {
  Graph(std::string name){step_graph::Node node;node.op=std::move(name);push_back(std::move(node));}
  Graph(const char* name):Graph(std::string{name}){}
};
struct Plan {std::string graph;uint64_t build;std::shared_ptr<const step_graph::Dataflow> provenance;};
uint64_t builds=0;
''' + key + r'''
Plan plan_step(const Graph& graph,const row_initialization::ReadyParents&,std::shared_ptr<const step_graph::Dataflow> provenance){
  if(graph[0].op=="fail")throw std::runtime_error("planner failure");return {graph[0].op,++builds,std::move(provenance)};
}
}
namespace chain_exec { struct StepSelection {}; }
namespace instruction_cache {
struct Record {};
}
struct Conv3x3wPacked {size_t bytes;bool host_dirty=true;};
struct StepValueMetadata {};
// Cache logic is tested without the runtime's optional timeline sink.
struct ScopedNativeSpan { explicit ScopedNativeSpan(const char*) {} void finish() {} };
''' + arena + cache + r'''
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
    StepPlanCache c;step_plan::Graph graph{"live-output"};
    const auto fresh=[] {return std::make_shared<Conv3x3wPacked>(Conv3x3wPacked{4096});};
    auto& first=c.get(graph);
    auto arena=c.acquire_arena(first);
    assert(arena && first.flushes==1);
    auto output=arena->take(true,4096,fresh);
    auto alias=output;
    const auto original=output.get(); output.reset();
    auto& second=c.get(graph);
    assert(&second==&first && c.acquire_arena(second)==arena && second.flushes==2);
    arena->next=0;
    auto next=arena->take(true,4096,fresh);
    const auto recycled=next.get();
    assert(original==alias.get() && recycled!=original && alias->host_dirty);
    next.reset();arena->next=0;
    assert(arena->take(true,4096,fresh).get()==recycled);
    arena->active=1;
    assert(!c.acquire_arena(second)); // no nested arena rewind
  }
  {
    StepPlanCache c;
    for(size_t i=0;i<c.kPlans;++i){auto& e=c.get(std::to_string(i));e.arena=std::make_shared<ReplayArena>();e.arena->active=1;}
    c.get("overflow");assert(c.entries.size()==c.kPlans+1); // Never evict an active arena to meet the soft limit.
  }
  {
    StepPlanCache c;step_plan::Graph graph{"boundary"};
    auto provenance=std::make_shared<const step_graph::Dataflow>(step_graph::trace(graph));
    const auto missing=c.get(graph).plan;
    row_initialization::ReadyParents parents{{{0,1},{7,{1,4,3,5},{60,15,5,1},0,"BFloat16",true,false}}};
    const auto ready=c.get(graph,parents,provenance).plan;
    assert(ready!=missing && ready->provenance==provenance && c.get(graph,parents).plan==ready);
    assert(c.get(graph).plan==missing);
    parents.begin()->second.sizes[1]=8;parents.begin()->second.strides[0]=120;
    const auto wider=c.get(graph,parents).plan;assert(wider!=ready);
    auto moved=parents;auto entry=*moved.begin();moved.clear();moved.emplace(row_declarations::Boundary{0,2},entry.second);
    assert(c.get(graph,moved).plan!=wider);
  }
  {
    StepPlanCache c;step_plan::Graph graph{"view"};step_graph::Value a;
    a.kind=step_graph::Value::Tensor_;a.t={0,{2,3},{3,1},0,"BFloat16",true,false};
    auto b=a;b.t.sid=1;
    graph[0].args={a,b};graph[0].out={b.t};graph[0].out_alias={-1};
    const auto baseline=c.get(graph).plan;
    auto changed=graph;changed[0].args[0].t.sizes[0]=3;assert(c.get(changed).plan!=baseline);
    changed=graph;changed[0].args[0].t.strides[0]=4;assert(c.get(changed).plan!=baseline);
    changed=graph;changed[0].args[0].t.offset=1;assert(c.get(changed).plan!=baseline);
    changed=graph;changed[0].args[1].t.sid=0;assert(c.get(changed).plan!=baseline);
    changed=graph;changed[0].out_alias[0]=1;assert(c.get(changed).plan!=baseline);
    assert(c.get(graph).plan==baseline);
  }
  {
    // Same flattened argument is not the same composite partition contract.
    StepPlanCache c;step_plan::Graph graph{"row-root"};step_graph::Value value;
    value.kind=step_graph::Value::Tensor_;value.t.sizes={2,8448};value.t.strides={8448,1};
    graph[0].args={value};const auto missing=c.get(graph).plan;
    graph[0].args[0].t.row_root_shape={2,64,4,33};const auto ready=c.get(graph).plan;
    assert(ready!=missing && c.get(graph).plan==ready);
    graph[0].args[0].t.row_root_shape={2,128,2,33};assert(c.get(graph).plan!=ready);
    graph[0].args[0].t.row_root_shape.clear();assert(c.get(graph).plan==missing);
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
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I"+str(root/"xdna_train/_native"),str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
