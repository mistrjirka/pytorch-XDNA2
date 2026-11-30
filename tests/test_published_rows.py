"""Raw row snapshots own buffers, not tensors, and reject changed logical values."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PublishedRowsTest(unittest.TestCase):
    def test_actual_publication_binding_versions_and_last_use(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("std::shared_ptr<const allocation_version::Identity> allocation_identity(")
        versions = native[start:native.index("// Prerequisite inspection", start)]
        execution = (root / "xdna_train/_native/chain_executor.inc").read_text()
        start = execution.index("struct PublishedRowSource {")
        record = execution[start:execution.index("using SavedSource =", start)]
        start = execution.index("std::optional<PublishedRowSource> capture_row_storage(")
        functions = execution[start:execution.index("std::optional<CompositeSource> capture_composite_source(", start)]
        start = execution.index("struct WrittenSource {")
        functions += execution[start:execution.index("struct ExecutorContract {", start)]
        ready_start = execution.index("struct ReadyRowSource {")
        ready_parser = execution[ready_start:execution.index("struct ReadyCopyTargets {", ready_start)]
        begin = execution.index("std::optional<window_inputs::RowStorage> describe_row_storage(")
        row_storage = execution[begin:execution.index("struct Grid {", begin)]
        source = r'''
#include "allocation_version.h"
#include "row_declarations.h"
#include "channel_writes.h"
#include "row_input_projection.h"
#include "row_scalar_read.h"
#include "scheduled_values.h"
#include <atomic>
#include <cassert>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
namespace at {
enum class ScalarType {BFloat16,Float};
}
namespace c10 {
struct BFloat16 {};
struct StorageImpl {};
template<class T>using weak_intrusive_ptr=std::weak_ptr<T>;
struct IntArrayRef {
  const std::vector<int64_t>& value;
  explicit IntArrayRef(const std::vector<int64_t>& v):value(v){}
  bool operator==(const IntArrayRef& b)const{return value==b.value;}
};
const char* toString(at::ScalarType dtype){return dtype==at::ScalarType::BFloat16?"BFloat16":"Float";}
}
constexpr int kXdnaType=1;
namespace at {
struct Tensor {
  std::shared_ptr<c10::StorageImpl> owner;
  std::vector<int64_t> shape{1,128,8,8},steps{8192,64,8,1};int64_t offset=0;bool cpu=false;
  ScalarType dtype=ScalarType::BFloat16;
  struct Storage {
    std::shared_ptr<c10::StorageImpl> owner;
    c10::StorageImpl* unsafeGetStorageImpl()const{return owner.get();}
    std::weak_ptr<c10::StorageImpl> getWeakStorageImpl()const{return owner;}
  };
  struct Device {int code;int type()const{return code;}};
  Storage storage()const{return {owner};}
  bool defined()const{return bool(owner);}
  bool is_neg()const{return false;}
  bool is_conj()const{return false;}
  Device device()const{return {cpu?0:1};}
  c10::IntArrayRef sizes()const{return c10::IntArrayRef(shape);}
  c10::IntArrayRef strides()const{return c10::IntArrayRef(steps);}
  int64_t storage_offset()const{return offset;}
  ScalarType scalar_type()const{return dtype;}
};
}
struct Conv3x3wPacked {
  int tag=17;std::vector<uint16_t> data=std::vector<uint16_t>(25600);
  void* ptr=data.data();size_t bytes=data.size()*sizeof(uint16_t);
};
struct XdnaConvRows {
  std::shared_ptr<void> buffer;Conv3x3wPacked* npu=nullptr;
  const uint16_t* base=nullptr;
  int64_t strips=1,row_stride=128,wp=10,rows=100,block_stride=12800,margin=11;
};
struct TypeMeta {
  at::ScalarType value=at::ScalarType::BFloat16;
  TypeMeta& operator=(at::ScalarType type){value=type;return *this;}
  template<class T>bool Match()const{return value==at::ScalarType::BFloat16;}
};
struct XdnaVirtualValue {
  std::shared_ptr<XdnaConvRows> rows;
  TypeMeta dtype;
  std::vector<int64_t> sizes{1,128,8,8},strides{8192,64,8,1};int64_t storage_offset=0;
};
struct XdnaAllocation {
  std::atomic<uint64_t> write_epoch{0};std::atomic<bool> pending_value{false};
  std::mutex virtual_mutex,pending_mutex;
  std::shared_ptr<int> pending_host_write;
  std::shared_ptr<const allocation_version::Identity> identity;
  std::shared_ptr<XdnaVirtualValue> virtual_value;
};
std::map<c10::StorageImpl*,XdnaAllocation*> allocations;
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage){auto it=allocations.find(storage);return it==allocations.end()?nullptr:it->second;}
''' + versions + row_storage + r'''
struct DeferredNode {
  struct Meta {int alias_arg=0;};
  struct View {
    std::weak_ptr<c10::StorageImpl> storage;
    bool defined=true;
    std::vector<int64_t> sizes,strides;
    int64_t offset=0;
    at::ScalarType dtype=at::ScalarType::BFloat16;
  };
  struct Value {
    std::optional<at::Tensor> tensor;
    bool isTensor()const{return tensor.has_value();}
    const at::Tensor& toTensor()const{return tensor.value();}
  };
  struct Write {size_t arg=0;bool list=false;std::vector<View> views;};
  bool done=true;
  std::vector<Value> inputs;
  std::vector<std::weak_ptr<c10::StorageImpl>> outputs;
  std::vector<Meta> out_meta{1};
  std::vector<Write> weak_writes;
};
struct Target {Conv3x3wPacked* buffer;int64_t block;};
struct OutsideSource {std::vector<Target> at;int64_t rs=0;};
struct Grid {
  mutable int calls=0;bool valid=true;
  std::optional<int64_t> row_offset(const XdnaConvRows&,int64_t,int64_t,int64_t)const {
    return valid ? std::optional<int64_t>{0} : std::nullopt;
  }
  std::optional<Target> npu_rows(const XdnaConvRows& rows,int64_t,int64_t,int64_t block)const{
    ++calls;return valid?std::optional<Target>(Target{rows.npu,block}):std::nullopt;
  }
};
std::atomic<uint64_t> g_published_row_bindings{0};
''' + record + functions + r'''
namespace torch::jit {using Stack=std::vector<DeferredNode::Value>;}
int argument_calls=0;
bool node_arguments(const DeferredNode& node,torch::jit::Stack& arguments) {
  ++argument_calls;arguments=node.inputs;
  for(const auto& write:node.weak_writes) {
    if(write.list || write.views.size()!=1 || !write.views[0].defined)return false;
    const auto& view=write.views[0];auto storage=view.storage.lock();if(!storage)return false;
    at::Tensor tensor;tensor.owner=std::move(storage);tensor.shape=view.sizes;tensor.steps=view.strides;
    tensor.offset=view.offset;tensor.dtype=view.dtype;
    if(write.arg>=arguments.size())arguments.resize(write.arg+1);
    arguments[write.arg].tensor=std::move(tensor);
  }
  return true;
}
namespace adam_engine {
const at::Tensor& tensor_argument_at(const step_graph::Argument& argument,const torch::jit::Stack& arguments,size_t) {
  assert(argument.elements.empty());return arguments.at(argument.index).toTensor();
}
}
''' + ready_parser + r'''
int main(){
  auto storage=std::make_shared<c10::StorageImpl>();std::weak_ptr<c10::StorageImpl> weak_storage=storage;
  at::Tensor tensor;tensor.owner=storage;XdnaAllocation allocation;allocations[storage.get()]=&allocation;
  DeferredNode node;node.outputs={storage};
  allocation.virtual_value=std::make_shared<XdnaVirtualValue>();
  auto buffer=std::make_shared<Conv3x3wPacked>();std::weak_ptr<Conv3x3wPacked> weak_buffer=buffer;
  allocation.virtual_value->rows=std::make_shared<XdnaConvRows>();
  allocation.virtual_value->rows->buffer=buffer;allocation.virtual_value->rows->npu=buffer.get();
  allocation.virtual_value->rows->base=buffer->data.data()+11*128;buffer.reset();
  const auto owners=storage.use_count();
  auto saved=capture_published_rows(node);assert(saved && storage.use_count()==owners && allocation.identity);
  {
    auto secondary_storage=std::make_shared<c10::StorageImpl>();
    XdnaAllocation secondary;allocations[secondary_storage.get()]=&secondary;
    secondary.virtual_value=std::make_shared<XdnaVirtualValue>();
    auto secondary_buffer=std::make_shared<Conv3x3wPacked>();
    secondary.virtual_value->rows=std::make_shared<XdnaConvRows>();
    secondary.virtual_value->rows->npu=secondary_buffer.get();
    secondary.virtual_value->rows->buffer=secondary_buffer;
    node.outputs.push_back(secondary_storage);
    auto buffer_rows=capture_published_rows(node,1);
    assert(buffer_rows && buffer_rows->rows.npu==secondary_buffer.get());
    assert(buffer_rows->rows.npu!=saved->rows.npu && !capture_published_rows(node,2));
    node.outputs[0].reset();assert(!capture_published_rows(node));
    assert(capture_published_rows(node,1));
    node.outputs={storage};allocations.erase(secondary_storage.get());
  }
  {
    auto part=saved->view;part.sid=5;part.sizes[1]=3;
    node.outputs.clear();node.done=false;
    node.inputs={{tensor}};
    node.inputs[0].tensor->shape=part.sizes;
    step_graph::Write write{part,step_graph::AliasedOutput{0,{0,{}}}};
    auto before=prepare_written_source(node,write);assert(before);
    assert(!capture_written_source(node,*before));
    node.inputs.clear();node.done=true;
    auto written=capture_written_source(node,*before);
    assert(written && written->view.sizes[1]==128 && storage.use_count()==owners);
    node.weak_writes={{0,false,{{storage,true,part.sizes,part.strides,part.offset,at::ScalarType::BFloat16}}}};
    auto capture=[&](const step_graph::Write& value)->std::optional<PublishedRowSource>{
      const auto request=prepare_written_source(node,value);
      return request?capture_written_source(node,*request):std::nullopt;
    };
    assert(capture(write));
    write.origin=step_graph::Argument{0,{}};assert(capture(write));
    write.origin=step_graph::Output{0};assert(!capture(write));
    write.origin=step_graph::AliasedOutput{1,{0,{}}};assert(!capture(write));
    write.origin=step_graph::AliasedOutput{0,{1,{}}};assert(!capture(write));
    write.origin=step_graph::AliasedOutput{0,{0,{}}};write.view.offset=127*64;
    assert(!capture(write));
    write.view=part;node.weak_writes[0].views[0].defined=false;
    assert(!capture(write));
    node.weak_writes.clear();node.outputs={storage};
  }
  {
    auto reader=std::make_shared<DeferredNode>();reader->done=false;reader->inputs={{tensor}};
    const std::vector<std::shared_ptr<DeferredNode>> order{reader};
    step_graph::Read read{saved->view,{0,{}},std::nullopt};read.view.sid=27;
    Grid geometry;
    auto ready=describe_ready_row_source(geometry,order,0,read);
    assert(ready && ready->view.sid==27 && ready->parent.physical_channels==128);
    assert(ready->parent.source.node==0 && ready->parent.source.argument==0);
    assert(storage.use_count()==owners+1);
    const int before=argument_calls;
    read.producer=0;assert(!describe_ready_row_source(geometry,order,0,read));read.producer.reset();
    assert(argument_calls==before); // A known writer never asks for ready boundary arguments.
    reader->weak_writes={{0,false,{{storage,true,tensor.shape,tensor.steps,tensor.offset,tensor.dtype}}}};
    reader->inputs[0].tensor.reset();
    assert(describe_ready_row_source(geometry,order,0,read) && storage.use_count()==owners);
    reader->weak_writes.clear();reader->inputs={{tensor}};
    read.view.pending=true;assert(!describe_ready_row_source(geometry,order,0,read));read.view.pending=false;
    read.argument.elements={0};assert(!describe_ready_row_source(geometry,order,0,read));read.argument.elements.clear();
    geometry.valid=false;assert(!describe_ready_row_source(geometry,order,0,read));geometry.valid=true;
    allocation.virtual_value->rows->row_stride=32;
    assert(!describe_ready_row_source(geometry,order,0,read));
    allocation.virtual_value->rows->row_stride=64;
    assert(!describe_ready_row_source(geometry,order,0,read)); // Two narrow planes are not canonical.
    allocation.virtual_value->rows->row_stride=128;
    allocation.virtual_value->storage_offset=1;
    assert(!describe_ready_row_source(geometry,order,0,read));allocation.virtual_value->storage_offset=0;
    allocation.pending_value=true;assert(!describe_ready_row_source(geometry,order,0,read));allocation.pending_value=false;
    reader->inputs[0].tensor->shape.clear();reader->inputs[0].tensor->steps.clear();reader->inputs[0].tensor->offset=73;
    read.view.sizes.clear();read.view.strides.clear();read.view.offset=73;
    auto scalar=describe_ready_row_source(nullptr,order,0,read);
    assert(scalar && scalar->view.sizes==saved->view.sizes && scalar->parent.physical_channels==128);
    read.view.offset=8192;reader->inputs[0].tensor->offset=8192;
    assert(!describe_ready_row_source(nullptr,order,0,read));
  }
  allocation.virtual_value.reset(); // A host read materialized NCHW, not a logical write.
  assert(!weak_buffer.expired());
  Grid grid;std::vector<std::shared_ptr<void>> keep;
  auto bound=published_row_input(tensor,grid,128,*saved,keep);
  assert(bound && bound->at.size()==1 && bound->at[0].buffer==saved->rows.npu && bound->rs==128);
  assert(keep.size()==1 && g_published_row_bindings==1);
  const int calls=grid.calls;
  ++allocation.write_epoch;assert(!published_row_input(tensor,grid,128,*saved,keep));--allocation.write_epoch;
  allocation.pending_value=true;assert(!published_row_input(tensor,grid,128,*saved,keep));allocation.pending_value=false;
  allocation.pending_host_write=std::make_shared<int>(0);assert(!published_row_input(tensor,grid,128,*saved,keep));allocation.pending_host_write.reset();
  for(int field=0;field<5;++field){
    auto changed=tensor;
    if(field==0)changed.shape[1]=64;
    if(field==1)changed.steps[0]++;
    if(field==2)changed.offset=1;
    if(field==3)changed.cpu=true;
    if(field==4)changed.dtype=at::ScalarType::Float;
    assert(!published_row_input(changed,grid,128,*saved,keep));
  }
  XdnaAllocation replacement;allocations[storage.get()]=&replacement;
  assert(!published_row_input(tensor,grid,128,*saved,keep));allocation_stamp(replacement);
  assert(!published_row_input(tensor,grid,128,*saved,keep));allocations[storage.get()]=&allocation;
  auto malformed=*saved;malformed.rows.row_stride=0;
  assert(!published_row_input(tensor,grid,128,malformed,keep));malformed.rows.buffer.reset();
  assert(!published_row_input(tensor,grid,0,*saved,keep));
  assert(grid.calls==calls && g_published_row_bindings==1);
  grid.valid=false;assert(!published_row_input(tensor,grid,128,*saved,keep));assert(keep.size()==1);
  assert(g_published_row_bindings==1);grid.valid=true;
  // Only ready raw rows publish. Missing/pending/affine-only values do not.
  allocation.virtual_value=std::make_shared<XdnaVirtualValue>();assert(!capture_published_rows(node));
  allocation.virtual_value->rows=std::make_shared<XdnaConvRows>(saved->rows);
  node.done=false;assert(!capture_published_rows(node));node.done=true;
  allocation.pending_value=true;assert(!capture_published_rows(node));allocation.pending_value=false;
  allocation.pending_host_write=std::make_shared<int>(0);assert(!capture_published_rows(node));allocation.pending_host_write.reset();
  allocation.virtual_value->rows->strips=2;assert(!capture_published_rows(node));allocation.virtual_value->rows->strips=1;
  allocation.virtual_value->dtype=at::ScalarType::Float;assert(!capture_published_rows(node));
  allocation.virtual_value.reset();keep.clear();
  scheduled_values::Store<row_declarations::Reference,PublishedRowSource> values;
  const row_declarations::Output output{7,0};const row_declarations::Written written{7,5};
  const row_declarations::Boundary boundary{0,2};
  values.require(output,2);values.require(written,3);values.require(boundary,4);
  assert(values.publish(output,*saved) && !values.find(written));
  assert(values.publish(written,*saved));assert(values.publish(boundary,*saved));saved.reset();
  tensor.owner.reset();allocations.clear();storage.reset();assert(weak_storage.expired() && !weak_buffer.expired());
  values.complete(2);assert(!weak_buffer.expired());values.complete(3);assert(!weak_buffer.expired());
  values.complete(4);assert(weak_buffer.expired());
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "published.cpp", Path(folder) / "published"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-omit-frame-pointer", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
