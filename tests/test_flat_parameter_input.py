"""Flat P handoffs retain the actual reader value and bound each DMA window."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from state_parameter_input import ParameterInput, emit_parameter_fields


class FlatParameterInputTest(unittest.TestCase):
    def test_separate_buffers_member_offsets_and_untouched_fields(self):
        from array import array
        from types import ModuleType,SimpleNamespace
        from unittest.mock import patch
        frames=ModuleType('split_transfers')
        frames.frame=lambda buffer,length,offset,**kw:dict(buffer=buffer,length=length,offset=offset,**kw)
        route=ModuleType('state_input_copy')
        source=array('H',(i%65536 for i in range(55*5120)))
        original=source.tobytes()
        temporary=SimpleNamespace(frame=SimpleNamespace(frame_bytes=32768))
        program=SimpleNamespace(placement=SimpleNamespace(memory=SimpleNamespace(
            stage=lambda _:SimpleNamespace(frame=lambda _:temporary))))
        for source_field in range(3):
            for destination_field in range(3):
                result=array('H',[0xbeef])*(80*5120)
                expected=result[:]
                for chunk in range(38):
                    a=(11+chunk)*5120+(2+source_field)*1024
                    b=(23+chunk)*5120+(2+destination_field)*1024
                    expected[b:b+1024]=source[a:a+1024]
                counts=[]
                def copy(program,dma,waves):
                    for a,b,byte_count in waves:
                        self.assertEqual((a['buffer'],b['buffer']),('source','destination'))
                        self.assertEqual(a['dims'],b['dims'])
                        (count,stride),(lanes,unit)=a['dims']
                        self.assertEqual((stride,lanes,unit),(5120,1024,1))
                        self.assertEqual(byte_count,count*2048)
                        self.assertLessEqual(byte_count,32768)
                        counts.append(count)
                        for chunk in range(count):
                            src=11*5120+source_field*1024+a['offset']+chunk*stride
                            dst=23*5120+destination_field*1024+b['offset']+chunk*stride
                            result[dst:dst+1024]=source[src:src+1024]
                route.copy_state_inputs=copy
                with patch.dict(sys.modules,{'split_transfers':frames,'state_input_copy':route}):
                    emit_parameter_fields(program,None,'destination','source',ParameterInput(38))
                self.assertEqual(counts,[16,16,6])
                self.assertEqual(result,expected)
                self.assertEqual(source.tobytes(),original)

    def test_state_copy_holds_one_slot_credit_across_fenced_waves(self):
        from types import SimpleNamespace as NS
        from unittest.mock import call
        from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
        from dma_program import ProgramDma
        from state_input_copy import copy_state_inputs
        from test_dma_program import DmaProgramTest, tile
        from split_transfers import frame

        fixture=DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        slot=NS(frame=NS(frame_bytes=64),offset=0)
        mem=NS(tile=tile(1),arena='arena',locks=tuple(range(12)))
        program=NS(array=NS(memory=[None,mem],shims=[None,tile(0)]),
                   placement=NS(memory=NS(stage=lambda _:NS(frame=lambda _:slot))))
        dma=ProgramDma()
        copy_state_inputs(program,dma,[(frame('src',32),frame('dst',32),32)]*3)
        free=lock_value_address(1,1,10)
        self.assertEqual([c for c in fixture.aiex.npu_write32.call_args_list if c.kwargs['address']==free],
                         [call(address=free,value=1),call(address=free,value=2*INPUT_PARTS)])
        self.assertEqual(fixture.events[0], 'npu_write32')
        self.assertEqual(fixture.events[-1], 'npu_write32')
        self.assertEqual(fixture.aiex.dma_await_task.call_count,3)
        self.assertFalse(dma.resources._leases)

    def test_actual_reader_lifetime_versions_and_window_targets(self):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None:self.skipTest('C++ compiler unavailable')
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        def section(start,end):
            first=native.index(start)
            return native[first:native.index(end,first)]
        job=section('struct DeferredHostJob {','// Runs registered DeferredHostJobs')
        retire=section('void retire_observed_device_value(','void mark_host_dirty(')
        value=section('using StateField =','MomentInputs native_moment_inputs(')
        # These planner metadata helpers query the real storage and are not
        # involved in the reader or field-window contracts tested below.
        metadata=section('// A compact weight\'s current Dense P pack', 'bool state_field_whole_view(')
        value=value.replace(metadata,'')
        value+=section('struct FlatParameterValue final','struct FlatInput {')
        value+='\nauto writable_state_field_input(const at::Tensor& t){return whole_state_field_input(t);}\n'
        native_moments=section('MomentInputs native_moment_inputs(','// A step of parameter q')
        emit=section('void append_state_field_input(','void append_gradient_field_input(')
        source=r'''
#include "allocation_version.h"
#include "deferred_jobs.h"
#include "adam_layout.h"
#include "state_fields.h"
#include <cassert>
#include <memory>
#include <mutex>
#include <map>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <variant>
using namespace adam_layout;
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
struct ShimBo {};
struct Conv3x3wPacked {ShimBo handle;ShimBo* bo=&handle;uint64_t bytes=uint64_t(1)<<34;};
struct PackedParameter;
struct LazyInside {};
std::atomic<uint64_t> g_deferred_job_ids{0};
''' +job+r'''
struct Allocation {std::mutex pending_mutex;std::shared_ptr<DeferredHostJob> pending_host_write;uint64_t epoch=7;
  std::shared_ptr<const allocation_version::Identity> identity=std::make_shared<const allocation_version::Identity>();};
using XdnaAllocation=Allocation;
''' +retire+r'''
namespace at {
constexpr int kBFloat16=0;
struct Storage {Allocation* allocation;const Storage* unsafeGetStorageImpl()const{return this;}};
struct Tensor {Storage owner;int64_t count=38025;bool negative=false,conjugate=false,contiguous=true;int64_t offset=0;
  const Storage& storage()const{return owner;}int64_t numel()const{return count;}
  bool defined()const{return true;}int scalar_type()const{return kBFloat16;}
  bool is_neg()const{return negative;}bool is_conj()const{return conjugate;}bool is_contiguous()const{return contiguous;}
  int64_t storage_offset()const{return offset;}int dim()const{return 4;}int64_t size(int i)const{return i<2?128:3;}};
}
Allocation* xdna_allocation_of(const at::Storage* storage){return storage->allocation;}
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp,const Allocation& a){return allocation_version::matches(stamp,a.identity,a.epoch);}
''' +value+r'''
Allocation* allocation_from_tensor(const at::Tensor& tensor){return tensor.owner.allocation;}
struct Param {int64_t cin=128,cout=128;std::array<std::optional<allocation_version::Stamp>,3> pmv;
  std::shared_ptr<Conv3x3wPacked> s=std::make_shared<Conv3x3wPacked>();};
''' +native_moments+r'''
struct FlatMember {int64_t base=600000,values;};
namespace program_selection {struct Program {};}
namespace chain_exec {
struct Entry {std::string family,key,args;std::map<std::string,int> selectors;};
using StreamList=std::vector<Entry>;
struct Target {ShimBo* bo;uint64_t off;};
using Targets=std::map<int,std::vector<Target>>;
}
namespace program_stream {
struct Catalogue {std::string submission_key(std::string,std::string key)const{return "adam:"+key;}};
const Catalogue& catalogue(){static Catalogue c;return c;}
}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
'''+emit+r'''
int main(){
  Allocation a;at::Tensor p{{&a}};auto buffer=std::make_shared<Conv3x3wPacked>();
  std::weak_ptr<Conv3x3wPacked> owner=buffer;
  int reads=0;
  auto reader=std::make_shared<DeferredHostJob>([&]{++reads;});a.pending_host_write=reader;
  reader->value=std::make_shared<const FlatParameterValue>(buffer,11,p.count,allocation_version::Stamp(a.identity,7));
  auto input=flat_parameter_input(p);assert(input && input->first==11);
  buffer.reset();assert(!owner.expired());
  for(int invalid=0;invalid<9;++invalid){
    const auto id=a.identity;
    if(invalid==0)++a.epoch;
    if(invalid==1)a.identity=std::make_shared<const allocation_version::Identity>();
    if(invalid==2)++p.count;
    if(invalid==3)reader->state=DeferredHostJob::State::Running;
    if(invalid==4)reader->state=DeferredHostJob::State::Dropped;
    if(invalid==5)p.negative=true;
    if(invalid==6)p.conjugate=true;
    if(invalid==7)p.contiguous=false;
    if(invalid==8)p.offset=1;
    assert(!flat_parameter_input(p));
    a.epoch=7;a.identity=id;p.count=38025;reader->state=DeferredHostJob::State::Pending;
    p.negative=p.conjugate=false;p.contiguous=true;p.offset=0;
  }
  reader->run_or_wait();reader->run_or_wait();
  assert(reads==1 && !reader->fn && reader->state==DeferredHostJob::State::Done);
  assert(flat_parameter_input(p)==input);
  ++a.epoch;assert(!flat_parameter_input(p));a.epoch=7;
  {
    struct Transient final : deferred_jobs::DeviceValue {};
    auto temporary=std::make_shared<const Transient>();std::weak_ptr<const Transient> weak=temporary;
    DeferredHostJob ordinary([]{});ordinary.value=temporary;temporary.reset();
    ordinary.run_or_wait();assert(!ordinary.value && weak.expired());
    auto make_reader=[&](bool fail){
      auto result=std::make_shared<DeferredHostJob>([fail]{if(fail)throw std::runtime_error("read failed");});
      result->value=input;return result;
    };
    auto failed=make_reader(true);a.pending_host_write=failed;
    for(int replay=0;replay<2;++replay){
      bool threw=false;try{failed->run_or_wait();}catch(const std::runtime_error&){threw=true;}
      assert(threw && !failed->value && !flat_parameter_input(p));
    }
    auto completed=make_reader(false);a.pending_host_write=completed;
    assert(completed->claim());completed->complete_claimed();
    assert(!completed->value && !flat_parameter_input(p));
    auto dropped=make_reader(false);a.pending_host_write=dropped;
    assert(!dropped->release() && dropped->state==DeferredHostJob::State::Dropped);
    assert(!dropped->value && !flat_parameter_input(p));
    a.pending_host_write=reader;
    Allocation retired;
    auto separate=std::make_shared<Conv3x3wPacked>();std::weak_ptr<Conv3x3wPacked> held=separate;
    retired.pending_host_write=std::make_shared<DeferredHostJob>([]{});
    retired.pending_host_write->value=std::make_shared<const FlatParameterValue>(separate,0,1,
        allocation_version::Stamp(retired.identity,7));
    separate.reset();
    retire_observed_device_value(&retired);assert(!held.expired()); // Pending reads still own their source.
    retired.pending_host_write->run_or_wait();assert(!held.expired());
    ++retired.epoch;retire_observed_device_value(&retired);assert(held.expired());
  }
  a.pending_host_write.reset();reader.reset();assert(!owner.expired());
  input.reset();assert(owner.expired());
  auto s=std::make_shared<Conv3x3wPacked>();
  for(auto pair:{std::pair<int64_t,int64_t>{-1,1},{0,0},{int64_t(s->bytes/10240),1025}}){
    bool failed=false;try{FlatParameterValue bad(s,pair.first,pair.second,{a.identity,7});}catch(const std::runtime_error&){failed=true;}assert(failed);
  }
  const int64_t values=(2*kFlatMaxChunks+3)*kChunk-7;
  FlatParameterValue large(s,500000,values,{a.identity,7});
  FlatMember target{600000,values};auto destination=std::make_shared<Conv3x3wPacked>();
  auto program=std::make_shared<const program_selection::Program>();
  chain_exec::StreamList streams;std::vector<chain_exec::Targets> targets;WeightUpdateOwners owners;
  append_state_field_input(large,target.base,target.values,StateField::Parameter,destination,program,streams,targets,owners);
  assert(streams.size()==3 && targets.size()==3 && owners.size()==3);
  assert(streams[0].key=="adam:param_n8160" && streams[2].key=="adam:param_n3");
  for(size_t i=0;i<3;++i){
    assert(targets[i].at(0)[0].bo==destination->bo && targets[i].at(2)[0].bo==s->bo && owners[i]==program);
    assert(targets[i].at(0)[0].off==(uint64_t(target.base)+i*kFlatMaxChunks)*kInObj*2);
    assert(targets[i].at(2)[0].off==(uint64_t(large.first)+i*kFlatMaxChunks)*kInObj*2);
    assert(targets[i].size()==2);
  }
  for(size_t from=0;from<3;++from)for(size_t to=0;to<3;++to){
    StateFieldValue field(s,500000,values,{a.identity,7},StateField(from),FlatStateOrder{});
    streams.clear();targets.clear();owners.clear();
    append_state_field_input(field,target.base,target.values,StateField(to),destination,program,streams,targets,owners);
    assert(streams.size()==3 && owners.size()==3);
    for(size_t i=0;i<3;++i){
      assert(targets[i].at(0)[0].off==((uint64_t(target.base)+i*kFlatMaxChunks)*kInObj+to*kChunk)*2);
      assert(targets[i].at(2)[0].off==((uint64_t(field.first)+i*kFlatMaxChunks)*kInObj+from*kChunk)*2);
    }
  }
  {
    Allocation ma,va;at::Tensor m{{&ma},147456},v{{&va},147456};Param target;
    auto ms=std::make_shared<Conv3x3wPacked>(),vs=std::make_shared<Conv3x3wPacked>();
    for(auto* allocation:{&ma,&va})allocation->pending_host_write=std::make_shared<DeferredHostJob>([]{});
    auto mv=std::make_shared<const StateFieldValue>(ms,0,m.count,allocation_version::Stamp(ma.identity,7),
        StateField::FirstMoment,NativeStateOrder{128,128});
    ma.pending_host_write->value=mv;
    va.pending_host_write->value=std::make_shared<const StateFieldValue>(vs,0,v.count,
        allocation_version::Stamp(va.identity,7),StateField::SecondMoment,NativeStateOrder{128,128});
    ma.pending_host_write->run_or_wait();va.pending_host_write->run_or_wait();
    assert(state_field_input(m)==mv && !flat_parameter_input(m));
    m.count=18;m.offset=567;m.contiguous=false;
    assert(state_field_owner(m)==mv && !state_field_input(m));
    m.negative=true;assert(!state_field_owner(m));m.negative=false;
    ++ma.epoch;assert(!state_field_owner(m));ma.epoch=7;
    m.count=147456;m.offset=0;m.contiguous=true;
    auto inputs=native_moment_inputs(target,m,v);assert(inputs[0]->state==ms && inputs[1]->state==vs);
    ++ma.epoch;assert(!native_moment_inputs(target,m,v)[0]);ma.epoch=7;
    target.pmv[1].emplace(ma.identity,7);assert(!native_moment_inputs(target,m,v)[0]);target.pmv[1].reset();
    target.cin=256;assert(!native_moment_inputs(target,m,v)[0]);target.cin=128;
    ma.pending_host_write->value=std::make_shared<const StateFieldValue>(ms,0,m.count,
        allocation_version::Stamp(ma.identity,7),StateField::FirstMoment,FlatStateOrder{});
    assert(native_moment_inputs(target,m,v)[0]);
    // Same-State role-swaps are read sources, not a reason to fall back: the
    // consumer captures every field before writing any destination.
    ma.pending_host_write->value=std::make_shared<const StateFieldValue>(target.s,0,m.count,
        allocation_version::Stamp(ma.identity,7),StateField::Parameter,NativeStateOrder{128,128});
    assert(native_moment_inputs(target,m,v)[0]->state==target.s);
    m.count=128;assert(!whole_state_field_input(m) && !whole_state_inputs(m,m,v));m.count=147456;
    for(auto role:{StateField::FirstMoment,StateField::SecondMoment}){
      ma.pending_host_write->value=std::make_shared<const StateFieldValue>(ms,0,m.count,
          allocation_version::Stamp(ma.identity,7),role,FlatStateOrder{});
      assert(state_field_input(m) && !flat_parameter_input(m));
      ++ma.epoch;retire_observed_device_value(&ma);assert(!ma.pending_host_write->value);ma.epoch=7;
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'flat.cpp',Path(directory)/'flat'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined',
                '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':unittest.main()
