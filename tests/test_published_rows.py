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
        start = execution.index("std::optional<PublishedRowSource> capture_published_rows(")
        functions = execution[start:execution.index("std::optional<CompositeSource> capture_composite_source(", start)]
        source = r'''
#include "allocation_version.h"
#include "step_graph.h"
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
  struct Storage {c10::StorageImpl* pointer;c10::StorageImpl* unsafeGetStorageImpl()const{return pointer;}};
  struct Device {int code;int type()const{return code;}};
  Storage storage()const{return {owner.get()};}
  bool defined()const{return bool(owner);}
  Device device()const{return {cpu?0:1};}
  c10::IntArrayRef sizes()const{return c10::IntArrayRef(shape);}
  c10::IntArrayRef strides()const{return c10::IntArrayRef(steps);}
  int64_t storage_offset()const{return offset;}
  ScalarType scalar_type()const{return dtype;}
};
}
struct Conv3x3wPacked {int tag=17;};
struct XdnaConvRows {
  std::shared_ptr<void> buffer;Conv3x3wPacked* npu=nullptr;
  int64_t strips=1,row_stride=128;
};
struct TypeMeta {
  at::ScalarType value=at::ScalarType::BFloat16;
  TypeMeta& operator=(at::ScalarType type){value=type;return *this;}
  template<class T>bool Match()const{return value==at::ScalarType::BFloat16;}
};
struct XdnaVirtualValue {
  std::shared_ptr<XdnaConvRows> rows;bool pending_dx=false;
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
''' + versions + r'''
struct DeferredNode {bool done=true;std::vector<std::weak_ptr<c10::StorageImpl>> outputs;};
struct Target {Conv3x3wPacked* buffer;int64_t block;};
struct OutsideSource {std::vector<Target> at;int64_t rs=0;};
struct Grid {
  mutable int calls=0;bool valid=true;
  std::optional<Target> npu_rows(const XdnaConvRows& rows,int64_t,int64_t,int64_t block)const{
    ++calls;return valid?std::optional<Target>(Target{rows.npu,block}):std::nullopt;
  }
};
std::atomic<uint64_t> g_published_row_bindings{0};
''' + record + functions + r'''
int main(){
  auto storage=std::make_shared<c10::StorageImpl>();std::weak_ptr<c10::StorageImpl> weak_storage=storage;
  at::Tensor tensor;tensor.owner=storage;XdnaAllocation allocation;allocations[storage.get()]=&allocation;
  DeferredNode node;node.outputs={storage};
  allocation.virtual_value=std::make_shared<XdnaVirtualValue>();
  auto buffer=std::make_shared<Conv3x3wPacked>();std::weak_ptr<Conv3x3wPacked> weak_buffer=buffer;
  allocation.virtual_value->rows=std::make_shared<XdnaConvRows>();
  allocation.virtual_value->rows->buffer=buffer;allocation.virtual_value->rows->npu=buffer.get();buffer.reset();
  const auto owners=storage.use_count();
  auto saved=capture_published_rows(node);assert(saved && storage.use_count()==owners && allocation.identity);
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
  allocation.virtual_value->pending_dx=true;assert(!capture_published_rows(node));allocation.virtual_value->pending_dx=false;
  allocation.virtual_value->rows->strips=2;assert(!capture_published_rows(node));allocation.virtual_value->rows->strips=1;
  allocation.virtual_value->dtype=at::ScalarType::Float;assert(!capture_published_rows(node));
  allocation.virtual_value.reset();keep.clear();
  scheduled_values::Store<int,PublishedRowSource> values;
  values.require(7,2);values.require(7,3);assert(values.publish(7,*saved));saved.reset();
  tensor.owner.reset();allocations.clear();storage.reset();assert(weak_storage.expired() && !weak_buffer.expired());
  values.complete(2);assert(!weak_buffer.expired());values.complete(3);assert(weak_buffer.expired());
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
