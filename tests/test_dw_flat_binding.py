"""Bind only an exact, pending, version-matched raw dW to a flat G target."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FlatDwBindingTest(unittest.TestCase):
    def test_actual_pending_source_and_target_binding(self):
        root = Path(__file__).resolve().parents[1]
        native = (root / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        def section(first, after):
            start = native.index(first)
            return native[start:native.index(after, start)]
        records = section('struct DwFlatTarget {', 'struct PendingDws {')
        value_record = section('struct RawDwDeviceValue final', 'std::shared_ptr<DeferredHostJob> raw_dw_reader(')
        methods = section('void register_flat_dw_read(', 'void bind_pending_dw_inputs(') + section('enum class DwInputRoute', 'void append_raw_flat_copy(')
        source = r'''
#include "dw_stream.h"
#include "adam_layout.h"
#include "optimizer_execution.h"
#include "allocation_version.h"
#include "deferred_jobs.h"
#include <cassert>
#include <memory>
#include <mutex>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("binding rejected");}while(false)
struct ShimBo {};
struct Conv3x3wPacked {ShimBo handle;ShimBo* bo=&handle;uint64_t bytes=65536;};
struct DeferredDwRows {};
struct XdnaConv3x3wDwRuntime {};
using Conv3x3wDwPlan=dw_stream::Plan;
struct Conv3x3wDwJob {};
struct DeferredHostJob {
  enum class State{Pending,Running,Done,Dropped};State state=State::Pending;
  std::mutex m;uint64_t id=0;deferred_jobs::Inputs inputs=deferred_jobs::Known{};
  std::shared_ptr<const deferred_jobs::DeviceValue> value;
};
''' + value_record + records + r'''
struct PendingDws {std::mutex m;std::vector<PendingDw> v;};
PendingDws& pending_dws(){static PendingDws registry;return registry;}
struct Allocation {
  std::mutex pending_mutex;
  std::shared_ptr<DeferredHostJob> pending_host_write;
  std::shared_ptr<const allocation_version::Identity> identity=std::make_shared<allocation_version::Identity>();
  uint64_t epoch=0;
};
namespace at {
struct Storage {Allocation* allocation;Storage* unsafeGetStorageImpl()const{return const_cast<Storage*>(this);}};
struct Tensor {
  Storage owner;std::array<int64_t,4> sizes{64,3,3,3};
  int rank=4;
  int dim()const{return rank;}int64_t size(size_t i)const{return sizes.at(i);}
  const Storage& storage()const{return owner;}
};
}
Allocation* xdna_allocation_of(at::Storage* owner){return owner->allocation;}
allocation_version::Stamp allocation_stamp(Allocation& a){
  return allocation_version::Stamp(a.identity,a.epoch);
}
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp,Allocation& a){
  return allocation_version::matches(stamp,a.identity,a.epoch);
}
deferred_jobs::Inputs pending_dw_inputs(const at::Tensor& t){return t.owner.allocation->pending_host_write->inputs;}
''' + methods + r'''
int main(){
  Allocation allocation;at::Tensor parameter{{nullptr}},gradient{{&allocation}};
  auto computation=std::make_shared<DeferredHostJob>(),reader=std::make_shared<DeferredHostJob>();reader->id=1;
  reader->inputs=deferred_jobs::Known{{{0,0}}};computation->inputs=reader->inputs;allocation.pending_host_write=reader;
  Conv3x3wDwPlan plan;plan.cin=3;plan.cout=64;plan.chunks=plan.cochunks=1;plan.passes={{"g1","--groups 1"}};
  auto rows=std::make_shared<DeferredDwRows>();XdnaConv3x3wDwRuntime runtime;
  auto& entries=pending_dws().v;
  entries.push_back({computation,&runtime,plan,std::make_shared<Conv3x3wDwJob>(),RawDwOutput{rows},0});
  reader->value=std::make_shared<const RawDwDeviceValue>(computation,rows,std::make_shared<const Conv3x3wDwPlan>(plan),
                                                       dw_stream::FlatGradient(3,64));
  optimizer_execution::Gradient declared{0,{1,{0}},optimizer_execution::DwGradient{0}};
  const deferred_batches::Bound demand(deferred_batches::Demand({0},{0}),{});
  auto find=[&]{return pending_dw_input(parameter,gradient,declared,demand);};
  auto input=find();assert(input && input->value->computation==computation && input->reader==reader && input->value->rows==rows);
  auto state=std::make_shared<Conv3x3wPacked>();
  auto target=[&]{return DwFlatTarget{state,0,dw_stream::FlatGradient(3,64)};};
  bind_flat_dw(*input,gradient,target());assert(std::get<RawDwOutput>(entries[0].output).flat->state==state);
  assert(find()->route==DwInputRoute::Raw);
  auto& flat=std::get<RawDwOutput>(entries[0].output).flat;flat.reset();
  for(auto status:{DeferredHostJob::State::Running,DeferredHostJob::State::Done}){
    computation->state=status;assert(find()->route==DwInputRoute::Raw);
  }
  computation->state=DeferredHostJob::State::Dropped;assert(!find());
  auto retained_entries=std::move(entries);
  computation->state=DeferredHostJob::State::Done;
  assert(find()->route==DwInputRoute::Raw);  // no registry entry, unread result owns its layout
  entries=std::move(retained_entries);
  computation->state=DeferredHostJob::State::Pending;
  reader->state=DeferredHostJob::State::Running;assert(!find());reader->state=DeferredHostJob::State::Pending;
  entries[0].plan.stride2=true;assert(!find());entries[0].plan.stride2=false;
  entries[0].plan.cin=4;assert(!find());entries[0].plan.cin=3;
  declared.source=optimizer_execution::ValueGradient{0};assert(!find());
  declared.source=optimizer_execution::DwGradient{2};assert(!find());declared.source=optimizer_execution::DwGradient{0};
  reader->inputs=deferred_jobs::Known{{{0,0},{7,7}}};assert(!find());reader->inputs=deferred_jobs::Known{{{0,0}}};
  const deferred_batches::Bound no_work(deferred_batches::Demand({},{}),{});
  assert(!pending_dw_input(parameter,gradient,declared,no_work));
  declared.source=optimizer_execution::ExternalGradient{};
  const deferred_batches::Bound external(deferred_batches::Demand({},{}),{0});
  assert(pending_dw_input(parameter,gradient,declared,external));
  auto derived=std::make_shared<DeferredHostJob>();derived->inputs=reader->inputs;
  allocation.pending_host_write=derived;
  assert(!pending_dw_input(parameter,gradient,declared,external));
  allocation.pending_host_write=reader;
  declared.source=optimizer_execution::DwGradient{0};
  // The actual center-tap wrapper declares its own reader and mapping. A
  // copied prerequisite list remains insufficient until this explicit link.
  register_flat_dw_read(gradient,derived,dw_stream::FlatGradient(3,64,dw_stream::CenterFlat{}));
  Allocation outer;outer.pending_host_write=derived;at::Tensor projected{{&outer}};
  auto point=parameter;point.sizes[2]=point.sizes[3]=1;
  auto center=pending_dw_input(point,projected,declared,demand);
  assert(center && center->value->gradient.kernel()==1 && center->reader==derived);
  auto linear=point;linear.rank=2;
  auto linear_source=pending_dw_input(linear,projected,declared,demand);
  assert(linear_source && linear_source->value==center->value);
  linear.rank=3;assert(!pending_dw_input(linear,projected,declared,demand));
  bind_flat_dw(*center,projected,DwFlatTarget{state,0,center->value->gradient});
  assert(flat && flat->gradient.kernel()==1);flat.reset();

  // Equal epochs do not authorize a replaced allocation. Changing the logical
  // writer, readiness, geometry or reader must leave the target unbound.
  for(int change=0;change<4;++change){
    input=find();assert(input);auto identity=allocation.identity;
    if(change==0)++allocation.epoch;
    if(change==1)allocation.identity=std::make_shared<allocation_version::Identity>();
    if(change==2)allocation.pending_host_write=std::make_shared<DeferredHostJob>();
    if(change==3)computation->state=DeferredHostJob::State::Running;
    bool rejected=false;try{const bool bound=bind_flat_dw(*input,gradient,target());rejected=!bound;}
    catch(const std::runtime_error&){rejected=true;}
    assert(rejected && !flat);
    allocation.epoch=0;allocation.identity=identity;allocation.pending_host_write=reader;
    computation->state=DeferredHostJob::State::Pending;
  }
  input=find();assert(input);
  bool rejected=false;try{bind_flat_dw(*input,gradient,DwFlatTarget{state,0,dw_stream::FlatGradient(4,64)});}
  catch(const std::runtime_error&){rejected=true;}assert(rejected && !flat);
  for(uint64_t offset:{64,65536}){
    rejected=false;try{DwFlatTarget bad{state,offset,dw_stream::FlatGradient(3,64)};}
    catch(const std::runtime_error&){rejected=true;}assert(rejected);
  }
  // Native first-state G reuses the same atomic binding and immutable reader.
  // A second consumer must see raw rows, never lose an already-bound target.
  {
    Allocation a;at::Tensor p{{nullptr}},g{{&a}};p.sizes=g.sizes={128,128,3,3};
    auto job=std::make_shared<DeferredHostJob>(),read=std::make_shared<DeferredHostJob>();job->id=13;read->id=14;
    job->inputs=read->inputs=deferred_jobs::Known{{{13,3}}};a.pending_host_write=read;
    Conv3x3wDwPlan native;native.cin=native.real_cin=native.cout=128;native.chunks=native.cochunks=2;
    native.passes={{"native","--groups 1"}};
    auto result=std::make_shared<DeferredDwRows>();
    read->value=std::make_shared<const RawDwDeviceValue>(job,result,std::make_shared<const Conv3x3wDwPlan>(native),dw_stream::FlatGradient(128,128));
    entries.clear();entries.push_back({job,&runtime,native,std::make_shared<Conv3x3wDwJob>(),RawDwOutput{result},3});
    optimizer_execution::Gradient source{0,{1,{0}},optimizer_execution::ExternalGradient{}};
    const deferred_batches::Bound allowed(deferred_batches::Demand({},{}),{13});
    auto input=pending_dw_input(p,g,source,allowed);assert(input && input->route==DwInputRoute::Producer);
    auto short_state=std::make_shared<Conv3x3wPacked>();
    bool rejected=false;try{bind_native_dw(*input,g,short_state);}catch(const std::runtime_error&){rejected=true;}
    assert(rejected && std::holds_alternative<RawDwOutput>(entries[0].output));
    auto destination=std::make_shared<Conv3x3wPacked>();destination->bytes=adam_layout::state_chunks(128,128)*adam_layout::kInObj*2;
    assert(bind_native_dw(*input,g,destination));
    assert(std::get<StateDwOutput>(entries[0].output).buffer==destination && saved_dw_rows(entries[0].output)==result);
    auto second=pending_dw_input(p,g,source,allowed);assert(second && second->route==DwInputRoute::Raw);
    assert(!bind_native_dw(*second,g,destination));
    assert(!bind_flat_dw(*second,g,DwFlatTarget{destination,0,dw_stream::FlatGradient(128,128)}));
    assert(std::holds_alternative<StateDwOutput>(entries[0].output));
  }
}
'''
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        with tempfile.TemporaryDirectory() as directory:
            cpp, binary = Path(directory) / 'binding.cpp', Path(directory) / 'binding'
            cpp.write_text(source)
            built = subprocess.run([compiler, '-std=c++20', '-O0', '-g', '-pthread',
                                    '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                                    '-I', str(root / 'xdna_train/_native'), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            checked = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == '__main__':
    unittest.main()
