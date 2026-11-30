"""Exercise actual dense-view clone admission without loading native/NPU code."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CloneViewsTest(unittest.TestCase):
    def test_actual_clone_preserves_whole_dense_rows(self):
        text = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin = text.index('at::Tensor clone_xdna(')
        clone = text[begin:text.index('\nat::Tensor leaky_relu_xdna(', begin)]
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>
#include <string>
#include <vector>
struct Rows {bool npu=true;};
struct XdnaVirtualValue;
namespace deferred_jobs {
struct DeviceValue {virtual ~DeviceValue()=default;};
struct Job {std::optional<uint64_t> producer=42;};
struct Known {std::vector<Job> jobs{{}};};
}
struct DeferredHostJob {
 std::mutex m;std::shared_ptr<const deferred_jobs::DeviceValue> value;
 std::variant<deferred_jobs::Known,int> inputs=deferred_jobs::Known{};
};
struct RawDwDeviceValue:deferred_jobs::DeviceValue {
 struct Gradient {int64_t count=195;int64_t values()const{return count;}} gradient;
 std::shared_ptr<DeferredHostJob> computation=std::make_shared<DeferredHostJob>();
};
struct Allocation {
 size_t bytes=390;std::shared_ptr<XdnaVirtualValue> value;
 bool field=false,current=true,registered=true;int64_t values=195,epoch=7;int dependents=0;
 std::mutex pending_mutex;std::shared_ptr<DeferredHostJob> pending_host_write;
};
int fallbacks=0,syncs=0,publications=0;
bool enabled=true;
namespace at {
constexpr int kBFloat16=1;
enum class MemoryFormat {Preserve,Contiguous,ChannelsLast};
struct Tensor {
 std::vector<int64_t> shape{195};std::shared_ptr<Allocation> owner=std::make_shared<Allocation>();
 bool contiguous=true,neg=false,conj=false;int type=1;int64_t offset=0;
 bool is_contiguous()const{return contiguous;}int64_t dim()const{return shape.size();}
 int64_t numel()const{int64_t n=1;for(auto x:shape)n*=x;return n;}
 int64_t size(int64_t d)const{return shape.at(d);}
 int scalar_type()const{return type;}int dtype()const{return type;}
 bool is_neg()const{return neg;}bool is_conj()const{return conj;}
 int64_t storage_offset()const{return offset;}size_t element_size()const{return 2;}
 struct Storage {
  Allocation* allocation;size_t nbytes()const{return allocation->bytes;}
  Allocation* unsafeGetStorageImpl()const{return allocation;}
 };
 Storage storage()const{return {owner.get()};}
 const std::vector<int64_t>& sizes()const{return shape;}
 Tensor view(const std::vector<int64_t>& sizes)const{auto out=*this;out.shape=sizes;return out;}
};
namespace native {
Tensor clone(const Tensor& self,std::optional<MemoryFormat>){++fallbacks;auto out=self;out.owner=std::make_shared<Allocation>();return out;}
}
}
struct XdnaLazySegment {at::Tensor source;int64_t source_epoch=0;};
struct XdnaVirtualValue {
 std::shared_ptr<Rows> rows=std::make_shared<Rows>();
 std::vector<int64_t> sizes{3,65,1,1};std::vector<XdnaLazySegment> segments;
 int64_t storage_offset=0;int dtype=1;
 bool exact_strides=true,epoch_current=true;
};
Allocation* xdna_allocation_of(Allocation* allocation){return allocation;}
int raw_bindings=0;
namespace adam_engine {
// Model the established authority lookup: real code checks pending-reader
// state/error, allocation stamp, BF16 flags and whole-root value count.
bool whole_state_field_input(const at::Tensor& t){
 return t.owner->field && t.owner->current && t.type==at::kBFloat16 && !t.neg && !t.conj &&
        t.contiguous && t.offset==0 && t.numel()==t.owner->values;
}
std::optional<int> bind_raw_dw_read(const at::Tensor& t,const RawDwDeviceValue::Gradient&,uint64_t producer){
 ++raw_bindings;
 // Actual binder checks registry/reader/computation/stamp; clone must use it,
 // never substitute the mere presence of a pending reader as authority.
 return t.owner->registered && t.owner->current && producer==42 ? std::optional<int>{1}:std::nullopt;
}
}
XdnaLazySegment plain_segment(const at::Tensor& t){return {t};}
namespace c10 {std::string str(const std::vector<int64_t>&){return "mock shape";}}
bool lazy_pointwise_enabled(){return enabled;}
bool lazy_debug(){return false;}
bool is_xdna(const at::Tensor&){return true;}
auto virtual_value_of(const at::Tensor& t){return t.owner->value;}
auto consumable_value_of(const at::Tensor& t){
 auto v=virtual_value_of(t);
 if(!v || t.shape!=v->sizes || t.offset!=v->storage_offset || !v->exact_strides)
  return std::shared_ptr<XdnaVirtualValue>{};
 // The real consumable lookup checks source epochs before syncing them.
 assert(v->epoch_current);++syncs;return v;
}
at::Tensor xdna_empty_like_layout(const at::Tensor& t){
 auto out=t;out.owner=std::make_shared<Allocation>();return out;
}
void set_virtual_value(const at::Tensor& t,std::shared_ptr<XdnaVirtualValue> v){
 ++publications;
 for(auto& segment:v->segments){
  segment.source_epoch=segment.source.owner->epoch;++segment.source.owner->dependents;
 }
 if(!v->segments.empty()){v->sizes=t.shape;v->rows.reset();}
 t.owner->value=std::move(v);
}
''' + clone + r'''
int main(){
 for(const std::vector<int64_t> shape:std::vector<std::vector<int64_t>>{
     {195},{3,65},{1,3,65},{3,65,1,1},{1,3,1,65,1},
     []{std::vector<int64_t> s(64,1);s.back()=195;return s;}()}) {
  for(auto format:{at::MemoryFormat::Preserve,at::MemoryFormat::Contiguous}) {
   at::Tensor input;input.shape=shape;input.owner->value=std::make_shared<XdnaVirtualValue>();
   const auto original=input.owner->value;const auto rows=original->rows;
   const int before=fallbacks,reads=syncs,published=publications;
   auto output=clone_xdna(input,format);
   assert(fallbacks==before && syncs==reads+1 && publications==published+1);
   assert(output.shape==shape && output.owner!=input.owner);
   assert(output.owner->value!=original && output.owner->value->rows==rows);
   assert(input.owner->value==original && original->sizes==std::vector<int64_t>({3,65,1,1}));
   // Replacing either allocation's recipe cannot change the other's recipe;
   // the completed immutable row owner survives release of the source.
   input.owner->value.reset();input.owner.reset();
   assert(output.owner->value->rows==rows);
  }
 }
 for(int invalid=0;invalid<13;++invalid){
  at::Tensor input;input.owner->value=std::make_shared<XdnaVirtualValue>();
  auto v=input.owner->value;auto format=at::MemoryFormat::Preserve;
  if(invalid==0)input.contiguous=false;
  if(invalid==1)input.offset=1;
  if(invalid==2)input.owner->bytes+=2;
  if(invalid==3)input.type=2;
  if(invalid==4)input.neg=true;
  if(invalid==5)input.conj=true;
  if(invalid==6)input.shape={};
  if(invalid==7)v->rows.reset();
  if(invalid==8)v->rows->npu=false;
  if(invalid==9)v->storage_offset=1;
  if(invalid==10)v->exact_strides=false;
  if(invalid==11)v->sizes={1,64,1,1};
  if(invalid==12)format=at::MemoryFormat::ChannelsLast;
  const int before=fallbacks,published=publications;
  auto output=clone_xdna(input,format);
  assert(fallbacks==before+1 && publications==published && input.owner->value==v);
 }
 // A field has NO virtual rows; its identity clone must register the old
 // source at a 4-D view, leaving actual snapshot submission to the barrier.
 for(const std::vector<int64_t> shape:std::vector<std::vector<int64_t>>{
     {195},{3,65},{1,3,65},{3,65,1,1},{1,3,1,65,1},
     []{std::vector<int64_t> s(64,1);s.back()=195;return s;}()}) {
  at::Tensor field;field.shape=shape;field.owner->field=true;
  const int before=fallbacks,reads=syncs;
  auto output=clone_xdna(field,std::nullopt);
  assert(fallbacks==before && syncs==reads && !field.owner->value);
  assert(output.shape==shape && output.owner!=field.owner);
  const auto value=output.owner->value;
  assert(value && !value->rows && value->segments.size()==1);
  const auto& segment=value->segments.front();
  assert(segment.source.owner==field.owner && segment.source.dim()==4);
  assert(segment.source.numel()==field.numel() && segment.source.size(1)>0);
  if(shape.size()==1)assert(segment.source.shape==std::vector<int64_t>({3,65,1,1}));
  assert(segment.source_epoch==7 && field.owner->dependents==1);
  // The source tensor and stamp survive release of the caller's alias.
  const auto owner=field.owner;field.owner.reset();
  assert(segment.source.owner==owner && segment.source_epoch==owner->epoch);
 }
 for(int invalid=0;invalid<12;++invalid){
  at::Tensor field;field.owner->field=true;auto format=at::MemoryFormat::Preserve;
  if(invalid==0)field.owner->current=false;
  if(invalid==1)field.owner->values=194;
  if(invalid==2)field.offset=1;
  if(invalid==3)field.contiguous=false;
  if(invalid==4)field.neg=true;
  if(invalid==5)field.conj=true;
  if(invalid==6)field.type=2;
  if(invalid==7)field.owner->bytes+=2;
  if(invalid==8)field.owner->bytes-=1;
  if(invalid==9)field.shape={};
  if(invalid==10)field.shape={0};
  if(invalid==11)format=at::MemoryFormat::ChannelsLast;
  const int before=fallbacks,published=publications;
  clone_xdna(field,format);
  assert(fallbacks==before+1 && publications==published && field.owner->dependents==0);
 }
 // Pending registered raw dW shares only its identity read with the clone.
 // The clone's authority lookup must not complete the producer or CPU reader.
 for(const std::vector<int64_t> shape:std::vector<std::vector<int64_t>>{{195},{3,65,1,1}}){
  at::Tensor raw;raw.shape=shape;
  raw.owner->pending_host_write=std::make_shared<DeferredHostJob>();
  const auto device=std::make_shared<RawDwDeviceValue>();raw.owner->pending_host_write->value=device;
  const int before=fallbacks,reads=syncs,bound=raw_bindings;
  auto output=clone_xdna(raw,std::nullopt);
  assert(fallbacks==before && syncs==reads && raw_bindings==bound+1);
  assert(output.owner!=raw.owner && output.shape==shape);
  const auto& segment=output.owner->value->segments.at(0);
  assert(segment.source.owner==raw.owner && segment.source.dim()==4 && segment.source_epoch==7);
  assert(raw.owner->pending_host_write->value==device && raw.owner->dependents==1);
 }
 for(int invalid=0;invalid<9;++invalid){
  at::Tensor raw;raw.owner->pending_host_write=std::make_shared<DeferredHostJob>();
  const auto device=std::make_shared<RawDwDeviceValue>();raw.owner->pending_host_write->value=device;
  if(invalid==0)raw.owner->pending_host_write->value=std::make_shared<deferred_jobs::DeviceValue>();
  if(invalid==1)raw.owner->current=false;
  if(invalid==2)raw.owner->registered=false;
  if(invalid==3)device->gradient.count=194;
  if(invalid==4)device->computation->inputs=1;
  if(invalid==5)std::get<deferred_jobs::Known>(device->computation->inputs).jobs.clear();
  if(invalid==6)std::get<deferred_jobs::Known>(device->computation->inputs).jobs[0].producer.reset();
  if(invalid==7)std::get<deferred_jobs::Known>(device->computation->inputs).jobs[0].producer=43;
  if(invalid==8)raw.offset=1;
  const int before=fallbacks,published=publications;
  clone_xdna(raw,std::nullopt);
  assert(fallbacks==before+1 && publications==published && raw.owner->dependents==0);
 }
 enabled=false;at::Tensor input;input.owner->value=std::make_shared<XdnaVirtualValue>();
 const int before=fallbacks;clone_xdna(input,std::nullopt);assert(fallbacks==before+1);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'clone.cpp'
            binary = cpp.with_suffix('')
            cpp.write_text(code)
            compiled = subprocess.run(
                ['c++', '-std=c++17', '-O1', '-fsanitize=address,undefined',
                 '-fno-pie', '-no-pie', str(cpp), '-o', str(binary)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            completed = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == '__main__':
    unittest.main()
