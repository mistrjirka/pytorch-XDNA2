"""Actual typed index owner/accessor retains physical rows and rejects stale authority."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]


class PoolIndexOwnerTest(unittest.TestCase):
 def test_actual_completed_index_owner_survives_observation_and_checks_epochs(self):
  native=(ROOT/'xdna_train/_native/tiled_pool_execution.inc').read_text()
  begin=native.index('struct IndexOwner final:');actual=native[begin:native.index('struct Exec final:',begin)]
  code=r'''
#include "row_copy.h"
#include <cassert>
#include <functional>
#include <memory>
#include <mutex>
namespace allocation_version {using Stamp=int;}
namespace deferred_jobs {struct DeviceValue {virtual ~DeviceValue()=default;virtual bool retain_after_host_read()const noexcept{return false;}};}
struct Conv3x3wPacked {void*bo=this;size_t bytes=567040;};
struct DeferredHostJob {enum class State {Pending,Done,Running};State state=State::Pending;
 std::mutex m;std::exception_ptr err;std::shared_ptr<const deferred_jobs::DeviceValue>value;std::function<void()>fn;};
struct Allocation {int epoch=7;std::mutex pending_mutex;std::shared_ptr<DeferredHostJob>pending_host_write;};
namespace c10 {struct IntArrayRef {std::vector<int64_t>items;template<class T>IntArrayRef(const T&v):items(v.begin(),v.end()){};};
 bool operator!=(const std::vector<int64_t>&left,const IntArrayRef&right){return left!=right.items;}}
namespace at {constexpr int kLong=1;struct Tensor {
 std::shared_ptr<Allocation>a=std::make_shared<Allocation>();bool valid=true,xdna=true,neg=false,conj=false,contiguous=true;
 int64_t offset=0;int dtype=kLong;std::vector<int64_t>shape{1,64,2,65};
 bool defined()const{return valid;}int scalar_type()const{return dtype;}int64_t dim()const{return shape.size();}
 int64_t storage_offset()const{return offset;}bool is_contiguous()const{return contiguous;}bool is_neg()const{return neg;}bool is_conj()const{return conj;}
 const auto&sizes()const{return shape;}
 struct Storage {Allocation*ptr;Allocation*unsafeGetStorageImpl()const{return ptr;}};Storage storage()const{return {a.get()};}
};}
bool is_xdna(const at::Tensor&t){return t.xdna;}Allocation*xdna_allocation_of(Allocation*a){return a;}
bool allocation_matches(int stamp,const Allocation&a){return stamp==a.epoch;}
namespace tiled_pool_exec {
''' +actual+r'''
}
int main(){
 at::Tensor tensor;auto job=std::make_shared<DeferredHostJob>();tensor.a->pending_host_write=job;
 const window_inputs::RowStorage layout{1,67,268,64,283520,68,4352,567040};
 auto rows=std::make_shared<Conv3x3wPacked>();std::weak_ptr<Conv3x3wPacked>weak=rows;
 job->value=std::make_shared<const tiled_pool_exec::IndexOwner>(rows,layout,std::array<int64_t,4>{1,64,2,65},7);
 auto owner=tiled_pool_exec::completed_indices(tensor);assert(owner && owner->layout.bytes==rows->bytes && owner->shape[3]==65);
 assert(owner->retain_after_host_read());
 job->fn=[rows]{};rows.reset();owner.reset();job->state=DeferredHostJob::State::Done;job->fn={};
 assert(!weak.expired() && tiled_pool_exec::completed_indices(tensor));
 for(int defect=0;defect<9;++defect){auto bad=tensor;
  if(defect==0)bad.offset=1;if(defect==1)bad.shape[3]--;if(defect==2)bad.contiguous=false;
  if(defect==3)bad.neg=true;if(defect==4)bad.conj=true;if(defect==5)bad.dtype=0;
  if(defect==6)bad.xdna=false;if(defect==7)bad.valid=false;if(defect==8)bad.shape.pop_back();
  assert(!tiled_pool_exec::completed_indices(bad));
 }
 ++tensor.a->epoch;assert(!tiled_pool_exec::completed_indices(tensor));--tensor.a->epoch;
 job->state=DeferredHostJob::State::Running;assert(!tiled_pool_exec::completed_indices(tensor));job->state=DeferredHostJob::State::Done;
 job->err=std::make_exception_ptr(std::runtime_error("failed"));assert(!tiled_pool_exec::completed_indices(tensor));job->err={};
 auto current=weak.lock();--current->bytes;assert(!tiled_pool_exec::completed_indices(tensor));++current->bytes;
 assert(tiled_pool_exec::completed_indices(tensor));current.reset();
 tensor.a->pending_host_write.reset();job.reset();assert(weak.expired());
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'owner.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
      '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

if __name__=='__main__':unittest.main()
