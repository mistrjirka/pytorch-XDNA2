"""Actual raw readback preserves device authority only for read-only aliases."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class RawRowHostCopyTest(unittest.TestCase):
    def test_actual_materialization_witness_and_failure_lifecycle(self):
        compiler = shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        native = (root / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        def section(start, end):
            at = native.index(start)
            return native[at:native.index(end, at)]
        witness = section('struct HostRowsCopy {', 'struct XdnaAllocation {')
        predicate = section('bool ready_row_value(', 'void clear_virtual_value(')
        body = section('void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation, bool retain_rows) {',
                       'struct SavedFieldRoot {')
        publication = section('void set_pending_host_write(', '// Coherency only:')
        code = r'''
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
struct XdnaAllocation;
struct Row {std::shared_ptr<int> buffer=std::make_shared<int>(1);const uint16_t* base=nullptr;void* npu=reinterpret_cast<void*>(1);};
struct XdnaVirtualValue {
  enum class Composite {None,Other};Composite composite=Composite::None;
  std::shared_ptr<Row> rows;
  std::vector<int> segments,operands;
  std::vector<int64_t> sizes{1,1,1,16},strides{16,16,16,1};
  int64_t storage_offset=0;int dtype=0;
};
''' + witness + r'''
enum class XdnaCoherency {Clean,HostDirty};
struct DeferredHostJob {};
struct XdnaAllocation {
  std::mutex virtual_mutex,pending_mutex;
  std::shared_ptr<XdnaVirtualValue> virtual_value;
  std::optional<HostRowsCopy> host_rows_copy;
  std::shared_ptr<DeferredHostJob> pending_host_write;
  std::atomic<uint64_t> write_epoch{7};
  XdnaCoherency coherency=XdnaCoherency::Clean;
  uint16_t canonical[16]{};
};
namespace c10 {
struct StorageImpl {XdnaAllocation* allocation;};
template<class T>struct intrusive_ptr {static T* reclaim_copy(T* value){return value;}};
struct Storage {StorageImpl* value;explicit Storage(StorageImpl* value):value(value){}};
enum class DispatchKey {PrivateUse1};
struct DispatchKeySet {explicit DispatchKeySet(DispatchKey){}};
struct TensorImpl {
  enum {VIEW};Storage storage;std::vector<int64_t> shape;
  TensorImpl(int,Storage storage,DispatchKeySet,int):storage(storage){}
  void set_sizes_and_strides(const std::vector<int64_t>& sizes,const std::vector<int64_t>&){shape=sizes;}
  void set_storage_offset(int64_t){}
};
template<class T,class... Args>auto make_intrusive(Args&&... args){return std::make_shared<T>(std::forward<Args>(args)...);}
}
namespace at {
struct Tensor {
  std::shared_ptr<c10::TensorImpl> impl;
  explicit Tensor(std::shared_ptr<c10::TensorImpl> value):impl(std::move(value)){}
  uint16_t* mutable_data_ptr(){return impl->storage.value->allocation->canonical;}
  const auto& sizes()const{return impl->shape;}
  int64_t size(size_t i)const{return impl->shape.at(i);}
};
}
XdnaAllocation* allocation_from_tensor(const at::Tensor& tensor){return tensor.impl->storage.value->allocation;}
std::atomic<uint64_t> g_lazy_materialized{0};
bool fail=false;
void run_pending_value(XdnaAllocation*){}
void sync_value_sources(const XdnaVirtualValue&){}
void record_lazy_write(const char*,std::chrono::steady_clock::time_point){}
void write_composite_into(const XdnaVirtualValue&,at::Tensor&){}
void write_virtual_into(const XdnaVirtualValue& value,uint16_t* dst,const std::vector<int64_t>&,int64_t,int64_t){
  dst[0]=99;if(fail)throw std::runtime_error("copy failed");
  for(int i=0;i<16;++i)dst[i]=value.rows->base[i];
}
''' + predicate + body + publication + r'''
int main(){
  XdnaAllocation allocation;c10::StorageImpl storage{&allocation};
  uint16_t data[16];for(int i=0;i<16;++i)data[i]=uint16_t(i+1);
  auto value=std::make_shared<XdnaVirtualValue>();value->rows=std::make_shared<Row>();value->rows->base=data;
  allocation.virtual_value=value;
  materialize_virtual(&storage,&allocation,true);
  assert(allocation.virtual_value==value && allocation.host_rows_copy && g_lazy_materialized==1);
  for(int i=0;i<16;++i)assert(allocation.canonical[i]==data[i]);
  materialize_virtual(&storage,&allocation,true);assert(g_lazy_materialized==1);
  materialize_virtual(&storage,&allocation,false);
  assert(!allocation.virtual_value && !allocation.host_rows_copy && g_lazy_materialized==1);
  allocation.virtual_value=value;allocation.host_rows_copy=HostRowsCopy{value,7};++allocation.write_epoch;
  materialize_virtual(&storage,&allocation,true);assert(g_lazy_materialized==2);
  auto other=std::make_shared<XdnaVirtualValue>(*value);allocation.virtual_value=other;
  materialize_virtual(&storage,&allocation,true);assert(g_lazy_materialized==3);
  allocation.host_rows_copy.reset();fail=true;
  bool rejected=false;try{materialize_virtual(&storage,&allocation,true);}catch(const std::runtime_error&){rejected=true;}
  assert(rejected && allocation.virtual_value==other && !allocation.host_rows_copy && g_lazy_materialized==3);
  fail=false;materialize_virtual(&storage,&allocation,true);assert(g_lazy_materialized==4);
  other->segments.push_back(1);
  materialize_virtual(&storage,&allocation,true);
  assert(!allocation.virtual_value && !allocation.host_rows_copy && g_lazy_materialized==5);
  other->segments.clear();allocation.virtual_value=other;allocation.host_rows_copy=HostRowsCopy{other,8};
  auto impl=c10::make_intrusive<c10::TensorImpl>(c10::TensorImpl::VIEW,c10::Storage(&storage),c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),0);
  set_pending_host_write(at::Tensor(impl),std::make_shared<DeferredHostJob>());
  assert(!allocation.virtual_value && !allocation.host_rows_copy && allocation.write_epoch==9);
  allocation.virtual_value=other;allocation.host_rows_copy=HostRowsCopy{other,9};
  rejected=false;try{set_pending_host_write(at::Tensor(impl),std::make_shared<DeferredHostJob>());}catch(const std::runtime_error&){rejected=true;}
  assert(rejected && allocation.virtual_value==other && allocation.host_rows_copy && allocation.write_epoch==9);
  std::weak_ptr<XdnaVirtualValue> weak=other;
  allocation.virtual_value.reset();other.reset();assert(weak.expired());
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'raw.cpp'
            source.write_text(code)
            binary = source.with_suffix('')
            result = subprocess.run([compiler, '-std=c++17', '-O0', '-fsanitize=address,undefined',
                                     '-fno-pie', '-no-pie', str(source), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
