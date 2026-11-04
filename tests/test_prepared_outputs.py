"""Prepared rows must preserve target identity and publish only at the node event."""
from pathlib import Path
import os,shutil,subprocess,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]

class PreparedOutputsTest(unittest.TestCase):
 def test_actual_publication_contract(self):
  compiler=shutil.which(os.environ.get('CXX','c++'))
  if compiler is None:self.skipTest('C++ compiler is unavailable')
  source=r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>
#define TORCH_CHECK(condition,...) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
struct Dims:std::vector<int64_t> {
 using std::vector<int64_t>::vector;
 Dims(const std::vector<int64_t>& x):std::vector<int64_t>(x){}
 bool equals(const std::vector<int64_t>& x)const{return static_cast<const std::vector<int64_t>&>(*this)==x;}
 bool operator==(const Dims& x)const{return equals(x);}
};
namespace at { enum class ScalarType { BFloat16,Float }; }
struct XdnaVirtualValue {
 enum class Composite { None,Other };
 std::shared_ptr<int> rows;
 std::vector<int> segments,operands;
 bool pending_dx=false;
 Composite composite=Composite::None;
 std::vector<int64_t> sizes,strides;
 int64_t storage_offset=0;
 at::ScalarType dtype=at::ScalarType::BFloat16;
};
struct XdnaAllocation {
 std::atomic<bool> pending_value{false};
 std::atomic<uint64_t> write_epoch{7};
 std::mutex pending_mutex,virtual_mutex;
 std::shared_ptr<int> pending_host_write;
 std::shared_ptr<XdnaVirtualValue> virtual_value;
 std::string failure;
};
namespace c10 {
 using IntArrayRef=Dims;
 struct StorageImpl { size_t bytes=8;XdnaAllocation allocation; };
 struct Storage {
  std::shared_ptr<StorageImpl> owner;
  StorageImpl* unsafeGetStorageImpl()const{return owner.get();}
  size_t nbytes()const{return owner->bytes;}
 };
}
namespace at {
 struct Tensor {
  struct Impl { c10::Storage storage;Dims sizes{1,1,2,2},strides{4,4,2,1};int64_t offset=0;bool contiguous=true,xdna=true;ScalarType dtype=ScalarType::BFloat16; };
  std::shared_ptr<Impl> impl;
  bool defined()const{return bool(impl);}
  c10::Storage storage()const{return impl->storage;}
  const Dims& sizes()const{return impl->sizes;}
  const Dims& strides()const{return impl->strides;}
  int64_t storage_offset()const{return impl->offset;}
  ScalarType scalar_type()const{return impl->dtype;}
  ScalarType dtype()const{return impl->dtype;}
  size_t dim()const{return sizes().size();}
  bool is_contiguous()const{return impl->contiguous;}
  int64_t numel()const{int64_t n=1;for(auto x:sizes())n*=x;return n;}
 };
}
namespace c10 {
 struct IValue {
  at::Tensor value;
  IValue()=default;IValue(at::Tensor x):value(std::move(x)){}
  bool isTensor()const{return value.defined();}
  const at::Tensor& toTensor()const{return value;}
 };
}
namespace torch::jit { using Stack=std::vector<c10::IValue>; }
struct DeferredOutMeta {
 int alias_arg=-1;bool defined=true;
 std::vector<int64_t> sizes{1,1,2,2},strides{4,4,2,1};
 at::ScalarType dtype=at::ScalarType::BFloat16;
};
using PreparedResult=std::variant<at::Tensor,std::shared_ptr<XdnaVirtualValue>>;
struct DeferredNode {
 bool done=false;
 std::optional<std::vector<PreparedResult>> prepared_results;
 std::vector<DeferredOutMeta> out_meta;
};
std::vector<std::string> events;
bool is_xdna(const at::Tensor& x){return x.defined()&&x.impl->xdna;}
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* p){return &p->allocation;}
XdnaAllocation* allocation_from_tensor(const at::Tensor& x){return xdna_allocation_of(x.storage().unsafeGetStorageImpl());}
void wait_pending_host_write(XdnaAllocation* a){events.push_back("wait");if(a->failure=="wait")throw std::runtime_error("wait");}
void materialize_dependents(XdnaAllocation* a){events.push_back("read:"+std::to_string(*a->virtual_value->rows));if(a->failure=="read")throw std::runtime_error("read");}
void release_pending_host_write(XdnaAllocation* a){events.push_back("retire");a->pending_host_write.reset();}
void set_virtual_value(const at::Tensor& t,std::shared_ptr<XdnaVirtualValue> v){
 events.push_back("publish");v->sizes=t.sizes();v->strides=t.strides();v->storage_offset=t.storage_offset();v->dtype=t.dtype();
 allocation_from_tensor(t)->virtual_value=std::move(v);
}
#include "prepared_outputs.inc"
at::Tensor tensor(int row){
 at::Tensor t;t.impl=std::make_shared<at::Tensor::Impl>();t.impl->storage.owner=std::make_shared<c10::StorageImpl>();
 auto v=std::make_shared<XdnaVirtualValue>();v->rows=std::make_shared<int>(row);v->sizes=t.sizes();v->strides=t.strides();
 allocation_from_tensor(t)->virtual_value=v;return t;
}
template<class F> void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}assert(caught);}
DeferredNode node(int arg){DeferredNode n;n.out_meta={{arg}};return n;}
int main(){
 for(int arg:{0,1,2,3}){
  auto target=tensor(10),result=tensor(99);auto* allocation=allocation_from_tensor(target);
  auto* identity=target.storage().unsafeGetStorageImpl();allocation->pending_host_write=std::make_shared<int>(1);allocation->pending_value=true;
  std::weak_ptr<int> rows=allocation_from_tensor(result)->virtual_value->rows;
  auto n=node(arg);torch::jit::Stack arguments(4);arguments[arg]=target;
  events.clear();stage_node_results(n,{result});assert(events.empty()&&!n.done);
  assert(*allocation->virtual_value->rows==10&&allocation->write_epoch==7); // earlier reader
  auto source_metadata=allocation_from_tensor(result)->virtual_value;
  publish_node_results(n,arguments);
  assert((events==std::vector<std::string>{"wait","read:10","retire","publish"}));
  assert(arguments.size()==1&&arguments[0].toTensor().storage().unsafeGetStorageImpl()==identity);
  assert(target.storage().unsafeGetStorageImpl()==identity&&*allocation->virtual_value->rows==99);
  assert(allocation->virtual_value!=source_metadata&&!allocation->pending_host_write&&!allocation->pending_value&&allocation->write_epoch==8);
  assert(!n.prepared_results&&!n.done); // normal execute_node owns completion
  source_metadata.reset();result={};arguments.clear();assert(!rows.expired());target={};assert(rows.expired());
 }
 // Even an alias sourced from its own old rows must not retain its target.
 {auto target=tensor(8);std::weak_ptr<at::Tensor::Impl> weak=target.impl;auto n=node(1);
  stage_node_results(n,{target});target={};assert(weak.expired());n.prepared_results.reset();}
 // Fresh values still leave the normal executor a sole reference to adopt.
 {auto n=node(-1);auto r=tensor(3);events.clear();stage_node_results(n,{r});r={};torch::jit::Stack args;
  publish_node_results(n,args);assert(events.empty()&&args[0].toTensor().impl.use_count()==1);}
 // Every target is validated before the first logical write.
 for(int invalid=0;invalid<8;++invalid){
  auto first=tensor(10),bad=tensor(20);auto n=node(0);n.out_meta.push_back({1});
  stage_node_results(n,{tensor(30),tensor(40)});torch::jit::Stack args{first,bad};
  if(invalid==0)bad.impl->offset=1;
  if(invalid==1)bad.impl->contiguous=false;
  if(invalid==2)bad.impl->storage.owner->bytes=10;
  if(invalid==3)bad.impl->sizes={1,1,1,4};
  if(invalid==4)bad.impl->strides={8,8,4,2};
  if(invalid==5)bad.impl->dtype=at::ScalarType::Float;
  if(invalid==6)args[1]=c10::IValue();
  if(invalid==7)args[1]=first;
  events.clear();rejects([&]{publish_node_results(n,args);});assert(events.empty());
  assert(*allocation_from_tensor(first)->virtual_value->rows==10&&allocation_from_tensor(first)->write_epoch==7);
 }
 for(auto failure:{"wait","read"}){
  auto target=tensor(10);auto* a=allocation_from_tensor(target);a->failure=failure;
  auto n=node(1);stage_node_results(n,{tensor(99)});torch::jit::Stack args(2);args[1]=target;
  events.clear();rejects([&]{publish_node_results(n,args);});
  assert(*a->virtual_value->rows==10&&a->write_epoch==7&&n.prepared_results);
 }
 // Invalid producers fail without installing any node state.
 for(int invalid=0;invalid<6;++invalid){
  auto r=tensor(1);auto* a=allocation_from_tensor(r);
  if(invalid==0)a->pending_value=true;
  if(invalid==1)a->pending_host_write=std::make_shared<int>(1);
  if(invalid==2)a->virtual_value->rows.reset();
  if(invalid==3)a->virtual_value->segments={1};
  if(invalid==4)a->virtual_value->storage_offset=1;
  if(invalid==5)r.impl->sizes={1,1,1,4};
  auto n=node(1);rejects([&]{stage_node_results(n,{r});});assert(!n.prepared_results);
 }
 {auto n=node(1);stage_node_results(n,{tensor(1)});rejects([&]{stage_node_results(n,{tensor(2)});});}
 {auto n=node(1);rejects([&]{stage_node_results(n,{});});n.done=true;rejects([&]{stage_node_results(n,{tensor(2)});});}
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'prepared.cpp';exe=Path(directory)/'prepared';cpp.write_text(source)
   subprocess.run([compiler,'-std=c++17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                   '-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(exe)],check=True)
   subprocess.run([str(exe)],check=True)

if __name__=='__main__':unittest.main()
