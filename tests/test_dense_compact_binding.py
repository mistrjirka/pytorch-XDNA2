"""Compile the production compact binding helper against a host BO/version fixture."""
from pathlib import Path
import subprocess
import tempfile
import unittest

NATIVE=Path(__file__).resolve().parents[1]/'xdna_train/_native'


class DenseCompactBinding(unittest.TestCase):
    def test_exact_device_owner_and_alias_version(self):
        body=(NATIVE/'chain_executor.inc').read_text().split('struct CompactDeviceSource {',1)[1].split('using SavedSource =',1)[0]
        code=r'''
#include "allocation_version.h"
#include "float_device_layout.h"
#include "row_declarations.h"
#include <atomic>
#include <cassert>
#include <mutex>

enum class XdnaCoherency { Clean, DeviceDirty, HostDirty };
struct Allocation {
  void* bo=this;
  size_t bytes=4096, generation=0;
  std::shared_ptr<const allocation_version::Identity> identity=std::make_shared<const allocation_version::Identity>();
  std::atomic<bool> pending_value{false};
  bool pending_host_write=false, virtual_value=false;
  std::mutex pending_mutex,virtual_mutex;
  XdnaCoherency coherency=XdnaCoherency::DeviceDirty;
};
struct StorageImpl { Allocation* owner; size_t size; };
namespace c10 { struct Storage {
  StorageImpl* impl;
  StorageImpl* unsafeGetStorageImpl() const {return impl;}
  size_t nbytes() const {return impl->size;}
}; }
namespace at { struct Tensor {
  c10::Storage s; step_graph::Tensor view;
  c10::Storage storage() const{return s;}
  bool is_neg()const{return false;} bool is_conj()const{return false;}
}; }
auto allocation_stamp(const Allocation& a) {return allocation_version::Stamp{a.identity,a.generation};}
bool allocation_matches(std::optional<allocation_version::Stamp> s,const Allocation& a) {
  return allocation_version::matches(s,a.identity,a.generation);
}
Allocation* xdna_allocation_of(StorageImpl* s) {return s->owner;}
bool tensor_view_matches(const at::Tensor& t, const step_graph::Tensor& v) {
  return row_declarations::same_view(t.view,v);
}
HELPER
int main() {
  step_graph::Tensor d{1,{8,100},{100,1},0,"BFloat16",true};
  Allocation a,b;StorageImpl saved_storage{&a,1600},new_storage{&b,1600};
  const at::Tensor t{{&saved_storage},d},old_alias=t,new_writer{{&new_storage},d};
  auto saved=capture_compact_device(t,d);assert(saved && saved->storage.impl==&saved_storage);
  assert(compact_device_current(old_alias,d,*saved));
  assert(!compact_device_current(new_writer,d,*saved));
  b.generation++;
  assert(compact_device_current(old_alias,d,*saved));
  a.generation++;
  assert(!compact_device_current(old_alias,d,*saved));
  a.coherency=XdnaCoherency::HostDirty; assert(!capture_compact_device(t,d));
  a.coherency=XdnaCoherency::Clean;
  a.pending_value=true; assert(!capture_compact_device(t,d)); a.pending_value=false;
  a.pending_host_write=true; assert(!capture_compact_device(t,d)); a.pending_host_write=false;
  a.virtual_value=true; assert(!capture_compact_device(t,d)); a.virtual_value=false;
  saved_storage.size=1602; assert(!capture_compact_device(t,d)); saved_storage.size=1600;
  a.bytes=1599; assert(!capture_compact_device(t,d)); a.bytes=4096;
  assert(capture_compact_device(t,d) && !capture_float_device(t,d));
  auto f=d; f.dtype="Float";StorageImpl fs{&b,3200};
  at::Tensor fp{{&fs},f};auto loss=capture_float_device(fp,f);assert(loss);
  auto reshaped=f; reshaped.sizes={800};reshaped.strides={1};
  assert(float_device_current(at::Tensor{{&fs},reshaped},reshaped,*loss));
}
'''.replace('HELPER','struct CompactDeviceSource {'+body)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test'
            subprocess.run(['c++','-std=c++20','-w','-I',str(NATIVE),'-x','c++','-','-o',str(path)],
                           input=code,text=True,check=True)
            subprocess.run([str(path)],check=True)


if __name__=='__main__':
    unittest.main()
