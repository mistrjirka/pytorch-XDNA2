"""Host and state dW share ownership, emission order and failure completion."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DwBatchTest(unittest.TestCase):
    def test_actual_mixed_batch_and_failed_claims(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()

        def section(begin, end):
            start = native.index(begin)
            return native[start:native.index(end, start)]

        outputs = section("struct HostDwOutput {", "struct PendingDws {")
        batch = section("struct DwBatch {", "// Planned consumers")
        claims = section("DwBatch claim_pending_dws(", "// The batch's passes")
        emission = section("void add_dw_batch(", "// A reader needs one registered dW.")
        submission = section("using WeightUpdateOwners =", "void XdnaConv3x3wDwRuntime::compute_state(")
        reader = section("void run_dw_batch(XdnaConv3x3wDwRuntime* rt, const Conv3x3wDwJob* own) {",
                         "// ---- Optimizer engine")
        state_claim = section("bool claim_state_dw(", "struct ParameterStates {")
        source = r'''
#include "deferred_batches.h"
#include <atomic>
#include <cassert>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>
struct ShimBo {int syncs=0;bool fail=false;};
struct Conv3x3wPacked {
  ShimBo handle;ShimBo* bo=&handle;void* ptr;
  std::vector<uint32_t> data;
  explicit Conv3x3wPacked(size_t bytes):data((bytes+3)/4){ptr=data.data();}
};
int allocations=0,unpacks=0,remaps=0,copy_failure=-1,unpack_failure=-1;
bool dispatch_failure=false,check_registry_unlocked=false;
std::vector<std::string> events;
std::mutex* registry_mutex=nullptr;
bool other_can_lock(std::mutex& mutex){
  bool result=false;
  std::thread probe([&]{result=mutex.try_lock();if(result)mutex.unlock();});
  probe.join();return result;
}
std::shared_ptr<Conv3x3wPacked> acquire_npu_out(size_t n){++allocations;return std::make_shared<Conv3x3wPacked>(n);}
int shim_bo_sync_from_device(ShimBo* b){++b->syncs;return b->fail ? -1 : 0;}
const char* shim_last_error(){return "fixture sync failure";}
struct ScopedMappedCpu {explicit ScopedMappedCpu(const char*){}};
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("fixture sync failure");}while(false)
struct Conv3x3wDwPlan {
  int tag=0;int64_t cin=1,cout=1;bool stride2=false;
  std::vector<int> passes;
  Conv3x3wDwPlan()=default;
  Conv3x3wDwPlan(const Conv3x3wDwPlan& p):tag(p.tag),cin(p.cin),cout(p.cout),stride2(p.stride2),passes(p.passes){
    if(copy_failure==tag)throw std::runtime_error("fixture plan copy failure");
  }
  Conv3x3wDwPlan(Conv3x3wDwPlan&&) noexcept=default;
  Conv3x3wDwPlan& operator=(const Conv3x3wDwPlan&)=default;
  Conv3x3wDwPlan& operator=(Conv3x3wDwPlan&&) noexcept=default;
};
namespace program_selection {struct Program {int image=0;};}
struct Conv3x3wDwJob {
  std::shared_ptr<const program_selection::Program> program;
  std::optional<uint64_t> producer;
  std::shared_ptr<const deferred_batches::Bound> batch;
  std::shared_ptr<int> operand;
};
uint64_t next_id=0;
struct DeferredHostJob {
  enum class State{Pending,Running,Done,Dropped};
  State state=State::Pending;
  std::mutex m;std::exception_ptr err;uint64_t id=next_id++;
  int completions=0;
  bool claim(){std::lock_guard<std::mutex> lock(m);if(state!=State::Pending)return false;state=State::Running;return true;}
  void complete_claimed(std::exception_ptr failure){
    if(check_registry_unlocked)assert(other_can_lock(*registry_mutex));
    assert(state==State::Running);state=State::Done;err=failure;++completions;
  }
};
struct ChainProgram {std::optional<int> program=1;};
namespace chain_exec {
using StreamList=std::vector<int>;using Targets=uint64_t;
void submit(ChainProgram&,const StreamList&,std::vector<Targets>&,ShimBo*,const char*){
  events.push_back("submit");if(dispatch_failure)throw std::runtime_error("fixture dispatch failure");
}
}
struct XdnaConv3x3wDwRuntime {
  static constexpr size_t kPassBytes=16;
  std::mutex mutex;std::optional<int> program=1;
  bool fail_load=false,fail_emit=false;
  void load_kernel(){if(fail_load)throw std::runtime_error("fixture load failure");}
  void pass_entries(ChainProgram*,chain_exec::StreamList& stream,std::vector<uint64_t>& targets,
                    ShimBo*,uint64_t off,const Conv3x3wDwPlan& p,const Conv3x3wDwJob&){
    assert(!other_can_lock(mutex));events.push_back("host"+std::to_string(p.tag));
    if(fail_emit)throw std::runtime_error("fixture emission failure");
    for(size_t i=0;i<p.passes.size();++i){stream.push_back(p.tag);targets.push_back(off+i*kPassBytes);}
  }
  void state_pass_entries(ChainProgram*,chain_exec::StreamList& stream,std::vector<uint64_t>& targets,
                          ShimBo*,const Conv3x3wDwPlan& p,const Conv3x3wDwJob&){
    assert(!other_can_lock(mutex));events.push_back("state"+std::to_string(p.tag));
    if(fail_emit)throw std::runtime_error("fixture emission failure");
    for(size_t i=0;i<p.passes.size();++i){stream.push_back(p.tag);targets.push_back(0);}
  }
  void compute_state(ShimBo*,const Conv3x3wDwPlan& p,const Conv3x3wDwJob&){
    assert(other_can_lock(mutex));events.push_back("separate"+std::to_string(p.tag));
  }
  static void unpack_pass(uint16_t* output,const Conv3x3wDwPlan& p,size_t,const float*){
    ++unpacks;if(unpack_failure==p.tag)throw std::runtime_error("fixture unpack failure");output[0]=p.tag;
  }
  static void stride2_taps(uint16_t* output,const uint16_t* phase,const Conv3x3wDwPlan&){++remaps;output[0]=phase[0]+100;}
};
ChainProgram& weight_update_program(int image){static ChainProgram p;assert(image==1);return p;}
std::vector<std::vector<int>> selected_parts;
ChainProgram* selected_chain_program(const program_selection::Program& selected,const chain_exec::StreamList& part){
  static ChainProgram p;selected_parts.push_back(part);selected_parts.back().push_back(-selected.image);return &p;
}
''' + submission + r'''
''' + outputs + r'''
struct PendingDws {std::mutex m;std::vector<PendingDw> v;};
PendingDws& pending_dws(){static PendingDws p;return p;}
std::atomic<uint64_t> g_planned_dw_claims{0};
''' + batch + claims + emission + reader + r'''
struct Param {
  XdnaConv3x3wDwRuntime* g_rt=nullptr;
  Conv3x3wDwPlan g_plan;
  std::shared_ptr<Conv3x3wDwJob> g_dw;
  std::shared_ptr<DeferredHostJob> g_job;
  std::shared_ptr<Conv3x3wPacked> s;
};
''' + state_claim + r'''
int main(){
  static_assert(std::is_nothrow_move_constructible_v<DwBatch::Item>);
  XdnaConv3x3wDwRuntime runtime,foreign;foreign.program=2;
  ChainProgram program;
  {  // An image change splits one submission and keeps stream order. Each stream keeps its own image.
    auto image=std::make_shared<program_selection::Program>();image->image=7;
    chain_exec::StreamList streams{1,2,3,4};std::vector<uint64_t> targets{0,0,0,0};
    WeightUpdateOwners owners{nullptr,image,image,nullptr};
    ChainProgram compatibility;events.clear();selected_parts.clear();
    submit_weight_update(&compatibility,streams,targets,owners,nullptr,"fixture");
    assert((events==std::vector<std::string>{"submit","submit","submit"}));
    assert((selected_parts==std::vector<std::vector<int>>{{2,3,-7}}));
    owners.pop_back();bool rejected=false;
    try{submit_weight_update(&compatibility,streams,targets,owners,nullptr,"fixture");}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);
    // No compatibility program exists for a stream without a choice: never a silent skip.
    owners={nullptr,image,image,nullptr};rejected=false;
    try{submit_weight_update(nullptr,streams,targets,owners,nullptr,"fixture");}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);
  }
  auto item=[&](int tag,DwOutput output,int passes=1,XdnaConv3x3wDwRuntime* rt=nullptr){
    auto job=std::make_shared<DeferredHostJob>();assert(job->claim());
    Conv3x3wDwPlan plan;plan.tag=tag;plan.passes.resize(passes);
    auto dw=std::make_shared<Conv3x3wDwJob>();dw->operand=std::make_shared<int>(tag);
    return DwBatch::Item{job,{job,rt?rt:&runtime,std::move(plan),dw,std::move(output),0}};
  };
  for(int failure=0;failure<=6;++failure){
    uint16_t first=0,last=0;
    auto state=std::make_shared<Conv3x3wPacked>(8);
    std::weak_ptr<Conv3x3wPacked> weak=state;
    DwBatch work;
    work.items.push_back(item(10,HostDwOutput{&first},2));
    work.items.push_back(item(20,StateDwOutput{state}));
    work.items.push_back(item(30,HostDwOutput{&last}));work.items.back().e.plan.stride2=true;
    std::vector<std::shared_ptr<DeferredHostJob>> jobs;
    std::vector<std::weak_ptr<int>> operands;
    for(auto& i:work.items){jobs.push_back(i.job);operands.push_back(i.e.dw->operand);}
    state.reset();assert(!weak.expired());
    int old_alloc=allocations,old_unpack=unpacks,old_remap=remaps;
    events.clear();runtime.fail_emit=failure==1;runtime.fail_load=failure==6;
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    std::exception_ptr error;
    try{
      add_dw_batch(work,&program,streams,targets,owners);
      assert((streams==std::vector<int>{10,10,20,30}));
      assert((targets==std::vector<uint64_t>{0,16,0,32}));
      assert((events==std::vector<std::string>{"host10","state20","host30"}));
      assert(allocations-old_alloc==1 && work.c->data.size()*4==48);
      if(failure==2)throw std::runtime_error("fixture submit failure");
      if(failure==3)work.c->handle.fail=true;
      if(failure==4)unpack_failure=10;
      if(failure==5)unpack_failure=30;
    }catch(...){error=std::current_exception();}
    auto result=finish_dw_batch(work,error);
    assert(bool(result)==bool(failure));
    for(auto& job:jobs)assert(job->state==DeferredHostJob::State::Done && job->completions==1 && job->err==result);
    for(auto& operand:operands)assert(operand.expired());
    if(!failure)assert(first==10 && last==130 && unpacks-old_unpack==3 && remaps-old_remap==1);
    if((failure<=3 && failure) || failure==6)assert(unpacks==old_unpack);
    runtime.fail_emit=false;runtime.fail_load=false;unpack_failure=-1;
    work.items.clear();assert(weak.expired());
  }
  // State-only work allocates no C tile and never synchronizes/unpacks G on the host.
  {
    DwBatch state_work;auto state=std::make_shared<Conv3x3wPacked>(8);
    state_work.items.push_back(item(41,StateDwOutput{state}));
    state_work.items.push_back(item(42,StateDwOutput{state},1,&foreign));
    int old_alloc=allocations,old_unpack=unpacks;events.clear();
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    add_dw_batch(state_work,&program,streams,targets,owners);
    assert((events==std::vector<std::string>{"state41","separate42"}) && (streams==std::vector<int>{41}));
    assert(!state_work.c && allocations==old_alloc && !finish_dw_batch(state_work,nullptr));
    assert(unpacks==old_unpack && state->handle.syncs==0);
    // A selected job joins this submission whatever its compatibility image, and
    // every stream records its choice.
    auto image=std::make_shared<program_selection::Program>();
    DwBatch chosen;chosen.items.push_back(item(43,StateDwOutput{state},1,&foreign));
    chosen.items.back().e.dw->program=image;
    chain_exec::StreamList more;std::vector<uint64_t> more_targets;WeightUpdateOwners more_owners;events.clear();
    add_dw_batch(chosen,&program,more,more_targets,more_owners);
    assert((events==std::vector<std::string>{"state43"}) && (more==std::vector<int>{43}));
    assert(more_owners.size()==1 && more_owners[0]==image && !finish_dw_batch(chosen,nullptr));
  }
  // Selected state snapshots survive entry deletion and are built before claims.
  {
    auto q=std::make_unique<Param>();q->g_rt=&runtime;q->g_plan.tag=51;q->g_plan.passes={0};
    q->s=std::make_shared<Conv3x3wPacked>(8);std::weak_ptr<Conv3x3wPacked> weak=q->s;
    q->g_dw=std::make_shared<Conv3x3wDwJob>();q->g_dw->operand=std::make_shared<int>(1);
    q->g_job=std::make_shared<DeferredHostJob>();auto job=q->g_job;
    DwBatch work;
    copy_failure=51;bool rejected=false;
    try{claim_state_dw(work,*q);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected && job->state==DeferredHostJob::State::Pending && work.items.empty() && q->g_dw);
    copy_failure=-1;assert(claim_state_dw(work,*q) && !q->g_dw);assert(!claim_state_dw(work,*q));
    q.reset();assert(!weak.expired());
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    add_dw_batch(work,&program,streams,targets,owners);assert(!finish_dw_batch(work,nullptr));
    assert(job->completions==1);work.items.clear();assert(weak.expired());
  }
  // A later allocating plan copy cannot leave earlier claimed host work Running.
  {
    auto a=item(61,HostDwOutput{nullptr}),b=item(62,HostDwOutput{nullptr});
    a.job->state=b.job->state=DeferredHostJob::State::Pending;
    pending_dws().v={a.e,b.e};registry_mutex=&pending_dws().m;
    check_registry_unlocked=true;copy_failure=62;bool failed=false;
    try{claim_pending_dws(&runtime,nullptr,deferred_batches::Bound(deferred_batches::Demand({0},{0}),{}));}catch(const std::runtime_error&){failed=true;}
    assert(failed && a.job->state==DeferredHostJob::State::Done && a.job->err && a.job->completions==1);
    assert(b.job->state==DeferredHostJob::State::Pending && !b.job->completions);
    copy_failure=-1;check_registry_unlocked=false;pending_dws().v.clear();
  }
  // An unbound reader owns only itself, on success and on every failure path.
  for(int failure=0;failure<5;++failure){
    uint16_t a=0,b=0;
    auto own=item(81,HostDwOutput{&a}),other=item(82,HostDwOutput{&b});
    other.job->state=DeferredHostJob::State::Pending;
    auto dw=own.e.dw;pending_dws().v={own.e,other.e};
    runtime.fail_load=failure==1;runtime.fail_emit=failure==2;
    dispatch_failure=failure==3;unpack_failure=failure==4?81:-1;
    bool failed=false;
    try{run_dw_batch(&runtime,dw.get());}catch(const std::runtime_error&){failed=true;}
    assert(failed==(failure!=0));
    assert(other.job->state==DeferredHostJob::State::Pending && !other.job->completions && other.e.dw->operand);
    assert(own.job->state==DeferredHostJob::State::Running && !own.job->completions);
    assert(pending_dws().v.size()==(failure==1?2:1));
    assert(bool(dw->operand)==(failure==1));
    if(!failure)assert(a==81 && b==0);
    runtime.fail_load=runtime.fail_emit=dispatch_failure=false;unpack_failure=-1;pending_dws().v.clear();
  }
  // A dispatch failure finishes the other jobs, but the direct caller owns its completion.
  {
    uint16_t a=0,b=0;
    auto own=item(71,HostDwOutput{&a}),other=item(72,HostDwOutput{&b});
    other.job->state=DeferredHostJob::State::Pending;
    auto dw=own.e.dw;
    dw->batch=std::make_shared<const deferred_batches::Bound>(deferred_batches::Demand({0},{0}),std::vector<uint64_t>{});
    pending_dws().v={own.e,other.e};dispatch_failure=true;bool failed=false;
    try{run_dw_batch(&runtime,dw.get());}catch(const std::runtime_error&){failed=true;}
    assert(failed && other.job->state==DeferredHostJob::State::Done && other.job->err);
    assert(own.job->state==DeferredHostJob::State::Running && !own.job->completions && !dw->operand);
    assert(pending_dws().v.empty());dispatch_failure=false;
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "dw_batch.cpp", Path(folder) / "dw_batch"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++20", "-O1", "-g", "-pthread",
                                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                                    "-I", str(root / "xdna_train/_native"), str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
