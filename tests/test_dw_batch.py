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

        outputs = section("class DeferredDwRows {", "struct PendingDws {")
        batch = section("struct DwBatch {", "// Planned consumers")
        claims = section("DwBatch claim_pending_dws(", "// TODO(npu-dma): the first dW")
        emission = section("void raw_pass_entries(", "// A reader needs one registered dW.")
        submission = section("using WeightUpdateOwners =", "// Plan B4: the step's dW")
        reader = section("void run_dw_batch(XdnaConv3x3wDwRuntime* rt, const Conv3x3wDwJob* own) {",
                         "void register_raw_dw(")
        registration = section("void register_raw_dw(", "// ---- Optimizer engine")
        state_claim = section("bool claim_state_dw(", "struct ParameterStates {")
        source = r'''
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "dw_stream.h"
#include "adam_layout.h"
#include <functional>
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
  ShimBo handle;ShimBo* bo=&handle;void* ptr;uint64_t bytes;
  std::vector<uint32_t> data;
  explicit Conv3x3wPacked(size_t n):bytes(n),data((n+3)/4){ptr=data.data();}
};
int allocations=0,unpacks=0,remaps=0,copy_failure=-1,unpack_failure=-1,flat_emits=0;
ShimBo* last_flat_state=nullptr;uint64_t last_flat_offset=0;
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
struct Conv3x3wDwPlan : dw_stream::Plan {
  int tag=0;
  std::vector<int> passes;
  Conv3x3wDwPlan(){cin=cout=real_cin=chunks=cochunks=1;}
  Conv3x3wDwPlan(const Conv3x3wDwPlan& p):dw_stream::Plan(p),tag(p.tag),passes(p.passes){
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
  std::function<void()> fn;
  deferred_jobs::Inputs inputs=deferred_jobs::Opaque{};
  std::shared_ptr<const deferred_jobs::DeviceValue> value;
  explicit DeferredHostJob(std::function<void()> work={}):fn(std::move(work)){}
  bool claim(){std::lock_guard<std::mutex> lock(m);if(state!=State::Pending)return false;state=State::Running;return true;}
  void run_or_wait(){
    if(claim()){
      std::exception_ptr failure;
      try{if(fn)fn();}catch(...){failure=std::current_exception();}
      fn=nullptr;complete_claimed(failure);
    }
    assert(state==State::Done);if(err)std::rethrow_exception(err);
  }
  void complete_claimed(std::exception_ptr failure){
    if(check_registry_unlocked)assert(other_can_lock(*registry_mutex));
    assert(state==State::Running);value.reset();state=State::Done;err=failure;++completions;
  }
};
struct ChainProgram {std::optional<int> program=1;};
namespace chain_exec {
using StreamList=std::vector<int>;using Targets=uint64_t;
void submit(ChainProgram&,const StreamList&,std::vector<Targets>&,ShimBo*,const char*){
  events.push_back("submit");if(dispatch_failure)throw std::runtime_error("fixture dispatch failure");
}
}
class DeferredDwRows;
struct XdnaConv3x3wDwRuntime {
  static constexpr size_t kPassBytes=16;
  std::mutex mutex;
  bool fail_emit=false;
  void pass_entries(chain_exec::StreamList& stream,std::vector<uint64_t>& targets,
                    ShimBo*,uint64_t off,const Conv3x3wDwPlan& p,const Conv3x3wDwJob&){
    assert(!other_can_lock(mutex));events.push_back("host"+std::to_string(p.tag));
    if(fail_emit)throw std::runtime_error("fixture emission failure");
    for(size_t i=0;i<p.passes.size();++i){stream.push_back(p.tag);targets.push_back(off+i*kPassBytes);}
  }
  void flat_pass_entries(chain_exec::StreamList& stream,std::vector<uint64_t>& targets,
                         ShimBo* raw,uint64_t off,const Conv3x3wDwPlan& p,const Conv3x3wDwJob& job,
                         const dw_stream::FlatGradient&,ShimBo* state,uint64_t state_offset){
    ++flat_emits;last_flat_state=state;last_flat_offset=state_offset;
    pass_entries(stream,targets,raw,off,p,job);
  }
  void state_pass_entries(chain_exec::StreamList& stream,std::vector<uint64_t>& targets,
                          ShimBo*,const Conv3x3wDwPlan& p,const Conv3x3wDwJob&,ShimBo* raw=nullptr,uint64_t offset=0){
    assert(!other_can_lock(mutex) && raw);events.push_back("state"+std::to_string(p.tag));
    if(fail_emit)throw std::runtime_error("fixture emission failure");
    for(size_t i=0;i<p.passes.size();++i){stream.push_back(p.tag);targets.push_back(offset+i*kPassBytes);}
  }
  void compute_state(std::shared_ptr<Conv3x3wPacked>,const Conv3x3wDwPlan&,
                     std::shared_ptr<Conv3x3wDwJob>,std::shared_ptr<DeferredDwRows>);
  static void unpack_pass(uint16_t* output,const Conv3x3wDwPlan& p,size_t,const float*){
    ++unpacks;if(unpack_failure==p.tag)throw std::runtime_error("fixture unpack failure");output[0]=p.tag;
  }
  static void stride2_taps(uint16_t* output,const uint16_t* phase,const Conv3x3wDwPlan&){++remaps;output[0]=phase[0]+100;}
};
std::vector<std::vector<int>> selected_parts;
ChainProgram* selected_chain_program(const program_selection::Program& selected,const chain_exec::StreamList& part){
  static ChainProgram p;selected_parts.push_back(part);selected_parts.back().push_back(-selected.image);return &p;
}
''' + submission + r'''
''' + outputs + r'''
struct PendingDws {std::mutex m;std::vector<PendingDw> v;};
PendingDws& pending_dws(){static PendingDws p;return p;}
std::atomic<uint64_t> g_planned_dw_claims{0};
''' + batch + claims + r'''
// Drain-start markers need real NPU memory: the hardware gate covers them.
std::atomic<uint64_t> g_dw_drain_reissues{0};
void mark_drain_starts(const DwBatch&){}
bool drain_start_lost(const DwBatch&){return false;}
template<class... A> void host_pass_entries(A&&...){}
''' + emission + reader + r'''
namespace at {struct Tensor {mutable std::shared_ptr<DeferredHostJob> pending;};}
bool fail_publication=false,async_enabled=false;
void set_pending_host_write(const at::Tensor& target,const std::shared_ptr<DeferredHostJob>& reader){
  events.push_back("publish");if(fail_publication)throw std::runtime_error("publication failure");target.pending=reader;
}
void register_pending_dw(PendingDw entry){
  events.push_back("register");entry.producer=entry.dw->producer;pending_dws().v.push_back(std::move(entry));
}
bool async_dw_enabled(){return async_enabled;}
struct DeferredJobLauncher {
  std::vector<std::shared_ptr<DeferredHostJob>> jobs;
  static DeferredJobLauncher& instance(){static DeferredJobLauncher value;return value;}
  void add(std::shared_ptr<DeferredHostJob> job){events.push_back("launch");jobs.push_back(std::move(job));}
};
''' + registration + r'''
struct Param {
  XdnaConv3x3wDwRuntime* g_rt=nullptr;
  Conv3x3wDwPlan g_plan;
  std::shared_ptr<Conv3x3wDwJob> g_dw;
  std::shared_ptr<DeferredHostJob> g_job;
  std::shared_ptr<DeferredDwRows> g_rows;
  std::shared_ptr<Conv3x3wPacked> s;
};
''' + state_claim + r'''
int main(){
  static_assert(std::is_nothrow_move_constructible_v<DwBatch::Item>);
  XdnaConv3x3wDwRuntime runtime,foreign;
  auto chosen_image=std::make_shared<program_selection::Program>();chosen_image->image=1;
  {  // An image change splits one submission and keeps stream order. Each stream keeps its own image.
    auto image=std::make_shared<program_selection::Program>();image->image=7;
    chain_exec::StreamList streams{1,2,3,4};std::vector<uint64_t> targets{0,0,0,0};
    WeightUpdateOwners owners{chosen_image,image,image,chosen_image};
    events.clear();selected_parts.clear();
    submit_weight_update(streams,targets,owners,nullptr,"fixture");
    assert((events==std::vector<std::string>{"submit","submit","submit"}));
    assert((selected_parts==std::vector<std::vector<int>>{{1,-1},{2,3,-7},{4,-1}}));
    owners.pop_back();bool rejected=false;
    try{submit_weight_update(streams,targets,owners,nullptr,"fixture");}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);
    // A stream without a choice is a planning bug (its dW or step runs on the
    // CPU), never a silent skip or a fixed-image fallback.
    owners={nullptr,image,image,chosen_image};rejected=false;
    try{submit_weight_update(streams,targets,owners,nullptr,"fixture");}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);
  }
  auto item=[&](int tag,DwOutput output,int passes=1,XdnaConv3x3wDwRuntime* rt=nullptr){
    auto job=std::make_shared<DeferredHostJob>();assert(job->claim());
    Conv3x3wDwPlan plan;plan.tag=tag;plan.passes.resize(passes);
    auto dw=std::make_shared<Conv3x3wDwJob>();dw->operand=std::make_shared<int>(tag);dw->program=chosen_image;
    return DwBatch::Item{job,{job,rt?rt:&runtime,std::move(plan),dw,std::move(output),0}};
  };
  for(int failure=0;failure<=5;++failure){
    uint16_t first=0,last=0;
    auto state=std::make_shared<Conv3x3wPacked>(8);
    std::weak_ptr<Conv3x3wPacked> weak=state;
    DwBatch work;
    auto first_rows=std::make_shared<DeferredDwRows>(),last_rows=std::make_shared<DeferredDwRows>();
    work.items.push_back(item(10,RawDwOutput{first_rows},2));
    work.items.push_back(item(20,StateDwOutput{state,std::make_shared<DeferredDwRows>()}));
    work.items.push_back(item(30,RawDwOutput{last_rows}));work.items.back().e.plan.stride2=true;
    auto first_plan=work.items.front().e.plan,last_plan=work.items.back().e.plan;
    std::vector<std::shared_ptr<DeferredHostJob>> jobs;
    std::vector<std::weak_ptr<int>> operands;
    for(auto& i:work.items){jobs.push_back(i.job);operands.push_back(i.e.dw->operand);}
    state.reset();assert(!weak.expired());
    int old_alloc=allocations,old_unpack=unpacks,old_remap=remaps;
    events.clear();runtime.fail_emit=failure==1;
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    std::exception_ptr error;
    try{
      add_dw_batch(work,streams,targets,owners);
      assert((streams==std::vector<int>{10,10,20,30}));
      assert((targets==std::vector<uint64_t>{0,16,32,48}));
      assert((events==std::vector<std::string>{"host10","state20","host30"}));
      assert(allocations-old_alloc==1 && work.c->data.size()*4==64);
      if(failure==2)throw std::runtime_error("fixture submit failure");
      if(failure==3)work.c->handle.fail=true;
      if(failure==4)unpack_failure=10;
      if(failure==5)unpack_failure=30;
    }catch(...){error=std::current_exception();}
    auto result=finish_dw_batch(work,error);
    assert(bool(result)==(failure>=1 && failure<=3));
    for(auto& job:jobs)assert(job->state==DeferredHostJob::State::Done && job->completions==1 && job->err==result);
    for(auto& operand:operands)assert(operand.expired());
    assert(first==0 && last==0 && unpacks==old_unpack && remaps==old_remap);
    std::weak_ptr<Conv3x3wPacked> raw_owner=work.c;
    work.items.clear();work.c.reset();assert(weak.expired());
    if(!result){
      assert(!raw_owner.expired() && first_rows->rows().offset==0 && last_rows->rows().offset==48);
      bool read_failed=false;
      try{read_dw_output(&first,first_plan,*first_rows);read_dw_output(&last,last_plan,*last_rows);}
      catch(const std::runtime_error&){read_failed=true;}
      assert(read_failed==(failure>=4));
      for(auto& job:jobs)assert(!job->err); // A host-read error is not a failed device computation.
      if(!failure)assert(first==10 && last==130 && unpacks-old_unpack==3 && remaps-old_remap==1);
      first_rows.reset();assert(!raw_owner.expired());last_rows.reset();assert(raw_owner.expired());
    }else{
      bool unpublished=false;try{first_rows->rows();}catch(const std::runtime_error&){unpublished=true;}
      assert(unpublished && raw_owner.expired());
    }
    runtime.fail_emit=false;unpack_failure=-1;
  }
  // The actual reader keeps raw rows alive, inherits computation identity,
  // and does not convert until a host asks. Dropping it cannot write a dead tensor.
  for(int failure=0;failure<3;++failure){
    auto rows=std::make_shared<DeferredDwRows>();
    auto buffer=std::make_shared<Conv3x3wPacked>(16);
    std::weak_ptr<Conv3x3wPacked> weak=buffer;
    auto computation=std::make_shared<DeferredHostJob>([rows,buffer,failure]{
      if(failure==1)throw std::runtime_error("fixture compute failure");
      rows->publish(buffer,0,1);
    });
    computation->inputs=deferred_jobs::Known{{{computation->id,0}}};
    Conv3x3wDwPlan plan;plan.tag=94;plan.passes={0};
    uint16_t destination=0;
    auto reader=raw_dw_reader(computation,rows,plan,&destination);
    const auto& inputs=std::get<deferred_jobs::Known>(reader->inputs).jobs;
    assert(inputs.size()==1 && inputs[0].id==computation->id && inputs[0].producer==0);
    buffer.reset();
    if(failure==2){
      auto* dead=new uint16_t(0);
      auto dropped=raw_dw_reader(computation,rows,plan,dead);
      dropped.reset();delete dead;
    }
    if(failure!=1)computation->run_or_wait();
    assert(destination==0 && !weak.expired());
    rows.reset();
    if(failure==1){
      // Failed computation has no rows. The host reader must propagate it,
      // not attempt conversion or synthesize an empty gradient.
      bool failed=false;try{reader->run_or_wait();}catch(const std::runtime_error&){failed=true;}
      assert(failed && destination==0 && reader->err);
    }else{
      reader->run_or_wait();assert(destination==94 && !reader->err);
    }
    assert(weak.expired());
  }
  // A failed computation before publication is propagated through the reader.
  {
    auto rows=std::make_shared<DeferredDwRows>();
    auto computation=std::make_shared<DeferredHostJob>([]{throw std::runtime_error("compute failed");});
    Conv3x3wDwPlan plan;plan.passes={0};uint16_t value=123;
    auto reader=raw_dw_reader(computation,rows,plan,&value);
    for(int i=0;i<2;++i){bool failed=false;try{reader->run_or_wait();}catch(const std::runtime_error&){failed=true;}
      assert(failed && value==123 && computation->completions==1);}
  }
  // Reject malformed publication for the whole batch before exposing any rows.
  {
    auto rows=std::make_shared<DeferredDwRows>();DwBatch work;
    work.items.push_back(item(95,RawDwOutput{rows}));
    work.items.push_back(item(96,RawDwOutput{nullptr}));
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    bool rejected=false;
    try{add_dw_batch(work,streams,targets,owners);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected && !work.c);
    assert(finish_dw_batch(work,std::make_exception_ptr(std::runtime_error("missing owner"))));
    bool unpublished=false;try{rows->rows();}catch(const std::runtime_error&){unpublished=true;}
    assert(unpublished);
  }
  // Both original emission and first-drain replay retain the same tee target.
  // The result owns raw C only, not the optimizer state after batch completion.
  {
    DwBatch work;auto rows=std::make_shared<DeferredDwRows>();
    auto state=std::make_shared<Conv3x3wPacked>(3*adam_layout::kInObj*2);
    std::weak_ptr<Conv3x3wPacked> weak=state;auto* target=state->bo;
    work.items.push_back(item(97,RawDwOutput{rows,DwFlatTarget{state,adam_layout::kInObj*2,dw_stream::FlatGradient(1,1)}}));
    state.reset();int before=flat_emits;
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    add_dw_batch(work,streams,targets,owners);
    assert(flat_emits==before+1 && last_flat_state==target && last_flat_offset==adam_layout::kInObj*2);
    host_pass_entries(work,streams,targets,owners);
    assert(flat_emits==before+2 && !weak.expired());
    assert(!finish_dw_batch(work,nullptr));
    work.items.clear();work.c.reset();assert(weak.expired() && rows->rows().buffer);
  }
  // State-only work retains immutable raw rows without converting G on the host.
  {
    DwBatch state_work;auto state=std::make_shared<Conv3x3wPacked>(8);
    state_work.items.push_back(item(41,StateDwOutput{state,std::make_shared<DeferredDwRows>()}));
    state_work.items.push_back(item(42,StateDwOutput{state,std::make_shared<DeferredDwRows>()},1,&foreign));
    int old_alloc=allocations,old_unpack=unpacks;events.clear();
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    add_dw_batch(state_work,streams,targets,owners);
    // Every job has a chosen image, so a second runtime's job joins too.
    assert((events==std::vector<std::string>{"state41","state42"}) && (streams==std::vector<int>{41,42}));
    assert(state_work.c && allocations==old_alloc+1 && !finish_dw_batch(state_work,nullptr));
    assert(unpacks==old_unpack && state->handle.syncs==0);
    // Every stream records its job's choice.
    auto image=std::make_shared<program_selection::Program>();
    DwBatch chosen;chosen.items.push_back(item(43,StateDwOutput{state,std::make_shared<DeferredDwRows>()},1,&foreign));
    chosen.items.back().e.dw->program=image;
    chain_exec::StreamList more;std::vector<uint64_t> more_targets;WeightUpdateOwners more_owners;events.clear();
    add_dw_batch(chosen,more,more_targets,more_owners);
    assert((events==std::vector<std::string>{"state43"}) && (more==std::vector<int>{43}));
    assert(more_owners.size()==1 && more_owners[0]==image && !finish_dw_batch(chosen,nullptr));
  }
  // Selected state snapshots survive entry deletion and are built before claims.
  {
    auto q=std::make_unique<Param>();q->g_rt=&runtime;q->g_plan.tag=51;q->g_plan.passes={0};
    q->s=std::make_shared<Conv3x3wPacked>(8);std::weak_ptr<Conv3x3wPacked> weak=q->s;
    q->g_dw=std::make_shared<Conv3x3wDwJob>();q->g_dw->operand=std::make_shared<int>(1);
    q->g_job=std::make_shared<DeferredHostJob>();auto job=q->g_job;
    q->g_rows=std::make_shared<DeferredDwRows>();
    DwBatch work;
    copy_failure=51;bool rejected=false;
    try{claim_state_dw(work,*q);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected && job->state==DeferredHostJob::State::Pending && work.items.empty() && q->g_dw);
    copy_failure=-1;assert(claim_state_dw(work,*q) && !q->g_dw);assert(!claim_state_dw(work,*q));
    q.reset();assert(!weak.expired());
    chain_exec::StreamList streams;std::vector<uint64_t> targets;WeightUpdateOwners owners;
    add_dw_batch(work,streams,targets,owners);assert(!finish_dw_batch(work,nullptr));
    assert(job->completions==1);work.items.clear();assert(weak.expired());
  }
  // Direct saved readers use the same emission/publication/error path as optimizer claims.
  for(int failure=0;failure<3;++failure){
    auto state=std::make_shared<Conv3x3wPacked>(8);
    std::weak_ptr<Conv3x3wPacked> weak_state=state;
    auto rows=std::make_shared<DeferredDwRows>();
    auto job=std::make_shared<Conv3x3wDwJob>();job->program=chosen_image;job->operand=std::make_shared<int>(1);
    Conv3x3wDwPlan plan;plan.tag=52;plan.passes={0};
    runtime.fail_emit=failure==1;dispatch_failure=failure==2;
    bool rejected=false;int old_unpack=unpacks;
    try{runtime.compute_state(state,plan,job,rows);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected==(failure!=0) && !job->operand && unpacks==old_unpack && other_can_lock(runtime.mutex));
    state.reset();assert(weak_state.expired());
    bool published=true;try{rows->rows();}catch(const std::runtime_error&){published=false;}
    assert(published==(failure==0));
    runtime.fail_emit=dispatch_failure=false;
  }
  // A later allocating plan copy cannot leave earlier claimed host work Running.
  {
    auto a=item(61,RawDwOutput{nullptr}),b=item(62,RawDwOutput{nullptr});
    a.job->state=b.job->state=DeferredHostJob::State::Pending;
    pending_dws().v={a.e,b.e};registry_mutex=&pending_dws().m;
    check_registry_unlocked=true;copy_failure=62;bool failed=false;
    try{claim_pending_dws(&runtime,nullptr,deferred_batches::Bound(deferred_batches::Demand({0},{0}),{}));}catch(const std::runtime_error&){failed=true;}
    assert(failed && a.job->state==DeferredHostJob::State::Done && a.job->err && a.job->completions==1);
    assert(b.job->state==DeferredHostJob::State::Pending && !b.job->completions);
    copy_failure=-1;check_registry_unlocked=false;pending_dws().v.clear();
  }
  // An unbound reader owns only itself, on success and on every failure path.
  for(int failure=0;failure<4;++failure){
    uint16_t a=0,b=0;
    auto own_rows=std::make_shared<DeferredDwRows>(),other_rows=std::make_shared<DeferredDwRows>();
    auto own=item(81,RawDwOutput{own_rows}),other=item(82,RawDwOutput{other_rows});
    auto plan=own.e.plan;
    other.job->state=DeferredHostJob::State::Pending;
    auto dw=own.e.dw;pending_dws().v={own.e,other.e};
    runtime.fail_emit=failure==1;
    dispatch_failure=failure==2;unpack_failure=failure==3?81:-1;
    bool failed=false;
    try{run_dw_batch(&runtime,dw.get());read_dw_output(&a,plan,*own_rows);}catch(const std::runtime_error&){failed=true;}
    assert(failed==(failure!=0));
    assert(other.job->state==DeferredHostJob::State::Pending && !other.job->completions && other.e.dw->operand);
    assert(own.job->state==DeferredHostJob::State::Running && !own.job->completions);
    assert(pending_dws().v.size()==1 && !dw->operand);
    if(!failure)assert(a==81 && b==0);
    runtime.fail_emit=dispatch_failure=false;unpack_failure=-1;pending_dws().v.clear();
  }
  // A dispatch failure finishes the other jobs, but the direct caller owns its completion.
  {
    uint16_t a=0,b=0;
    auto own_rows=std::make_shared<DeferredDwRows>(),other_rows=std::make_shared<DeferredDwRows>();
    auto own=item(71,RawDwOutput{own_rows}),other=item(72,RawDwOutput{other_rows});
    auto plan=own.e.plan;
    other.job->state=DeferredHostJob::State::Pending;
    auto dw=own.e.dw;
    dw->batch=std::make_shared<const deferred_batches::Bound>(deferred_batches::Demand({0},{0}),std::vector<uint64_t>{});
    pending_dws().v={own.e,other.e};dispatch_failure=true;bool failed=false;
    try{run_dw_batch(&runtime,dw.get());read_dw_output(&a,plan,*own_rows);}catch(const std::runtime_error&){failed=true;}
    assert(failed && other.job->state==DeferredHostJob::State::Done && other.job->err);
    assert(own.job->state==DeferredHostJob::State::Running && !own.job->completions && !dw->operand);
    assert(pending_dws().v.empty());dispatch_failure=false;
  }
  // Registration publishes the reader before exposing work to the launcher.
  // The captured operands outlive the caller, not the completed computation.
  for(bool launch:{false,true}) {
    at::Tensor gradient;uint16_t destination=0;
    Conv3x3wDwPlan plan;plan.tag=91;plan.passes={0};
    auto job=std::make_shared<Conv3x3wDwJob>();job->producer=0;job->program=chosen_image;
    job->operand=std::make_shared<int>(7);std::weak_ptr<int> operand=job->operand;
    async_enabled=launch;events.clear();
    register_raw_dw(gradient,&destination,&runtime,plan,job);
    assert((events==(launch ? std::vector<std::string>{"publish","register","launch"} :
                             std::vector<std::string>{"publish","register"})));
    const auto& inputs=std::get<deferred_jobs::Known>(gradient.pending->inputs).jobs;
    assert(inputs.size()==1 && inputs[0].producer==0 && destination==0);
    assert(pending_dws().v.size()==1 && pending_dws().v[0].producer==0);
    job.reset();assert(!operand.expired());
    gradient.pending->run_or_wait();assert(destination==91 && operand.expired() && pending_dws().v.empty());
    DeferredJobLauncher::instance().jobs.clear();async_enabled=false;
  }
  {
    at::Tensor gradient;uint16_t destination=0;Conv3x3wDwPlan plan;plan.passes={0};
    auto job=std::make_shared<Conv3x3wDwJob>();job->program=chosen_image;
    fail_publication=true;events.clear();bool failed=false;
    try{register_raw_dw(gradient,&destination,&runtime,plan,job);}catch(const std::runtime_error&){failed=true;}
    assert(failed && !gradient.pending && pending_dws().v.empty() && DeferredJobLauncher::instance().jobs.empty());
    assert((events==std::vector<std::string>{"publish"}) && destination==0);fail_publication=false;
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
