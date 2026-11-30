"""Direct pure regressions for the scoped partial-state review corrections."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'xdna_train/_native/torch_xdna_device.cpp'

class PartialStateReviewFixesTest(unittest.TestCase):
 def compile_run(self,source):
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'check.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
   self.assertEqual(result.returncode,0,result.stderr)
 def test_actual_shared_root_guard_declines_without_reading_views(self):
  text=NATIVE.read_text();start=text.index('  if(ms.size()!=ps.size() || vs.size()!=ps.size())return false;')
  guard=text[start:text.index('  std::vector<bool> done(',start)]
  self.compile_run(r'''
#include <cassert>
#include <set>
#include <vector>
namespace c10 {struct StorageImpl {};}
struct Tensor {const c10::StorageImpl* root;bool defined()const{return root;}
 struct Storage {const c10::StorageImpl*root;const auto*unsafeGetStorageImpl()const{return root;}};
 Storage storage()const{return {root};}
 // Deliberately no View/offset/strides access: unselected invalid views must
 // not be examined by the pre-route allocation-alias guard.
};
bool admitted(const std::vector<Tensor>&ps,const std::vector<Tensor>&ms,const std::vector<Tensor>&vs){
'''+guard+r'''
 return true;
}
int main(){c10::StorageImpl a,b,c,d,e,f;
 assert(admitted({{&a}},{{&b}},{{&c}}));
 assert(!admitted({{&a}},{{&a}},{{&c}}));
 assert(!admitted({{&a},{&b}},{{&c},{&d}},{{&e},{&a}}));
 assert(!admitted({{&a}}, {},{{&c}}));
 assert(!admitted({{nullptr}},{{&b}},{{&c}}));
 assert(admitted({{&a},{&b}},{{&c},{&d}},{{&e},{&f}}));
}
''')
 def test_actual_flat_P_publication_retains_coefficient_input_authority(self):
  text=NATIVE.read_text();start=text.index('allocation_version::Stamp finish_state_root(const at::Tensor& tensor,const StateFieldValue& output) {')
  first=text.index('  std::shared_ptr<const StateFieldValue> value;',start)
  publication=text[first:text.index('  std::lock_guard<std::mutex> lock(reader->m);',first)]
  first=text.index('std::shared_ptr<const FlatParameterValue> flat_parameter_input(')
  getter=text[first:text.index('\n}',first)+2]
  self.compile_run(r'''
#include "state_fields.h"
#include <cassert>
#include <memory>
using StateField=state_fields::Field;using FlatStateOrder=state_fields::Flat;
struct StateFieldValue {std::shared_ptr<int>state;int first,values,stamp;StateField field;state_fields::Order order;
 StateFieldValue(std::shared_ptr<int>s,int f,int n,int v,StateField role,state_fields::Order o):state(s),first(f),values(n),stamp(v),field(role),order(o){}
 virtual ~StateFieldValue()=default;
};
struct FlatParameterValue final:StateFieldValue {
 FlatParameterValue(std::shared_ptr<int>s,int f,int n,int v):StateFieldValue(s,f,n,v,StateField::Parameter,FlatStateOrder{}){}
};
namespace at {struct Tensor {};}
std::shared_ptr<const StateFieldValue>current;
auto state_field_input(const at::Tensor&){return current;}
'''+getter+r'''
void publish(const StateFieldValue&output){int stamp=9;
'''+publication+r'''
 current=std::move(value);
}
int main(){at::Tensor tensor;auto buffer=std::make_shared<int>(1);
 for(int role=0;role<3;++role)for(bool native:{false,true}){
  state_fields::Order order=FlatStateOrder{};if(native)order=state_fields::Native{256,128};
  StateFieldValue output{buffer,0,294912,7,StateField(role),order};
  publish(output);
  assert(current->values==output.values && current->field==output.field && current->order.index()==order.index() && current->stamp==9);
  const auto coefficient=flat_parameter_input(tensor);
  assert(bool(coefficient)==(!native && role==0));
  if(coefficient)assert(coefficient->state==buffer && coefficient->first==0);
 }
}
''')
 def test_actual_allocation_lookup_accepts_const_storage_without_cast(self):
  text=NATIVE.read_text();start=text.index('XdnaAllocation* xdna_allocation_of(const c10::StorageImpl* storage) {')
  lookup=text[start:text.index('\n}',start)+2]
  self.compile_run(r'''
#include <cassert>
#include <cstdint>
#include <type_traits>
struct XdnaAllocation {uint64_t magic;};
constexpr uint64_t kXdnaAllocationMagic=42;
struct XdnaAllocator {static void deleter(void*){}};
struct DataPtr {void(*deleter)(void*);void*context;
 auto get_deleter()const{return deleter;}void*get_context()const{return context;}};
namespace c10 {struct StorageImpl {DataPtr ptr;const DataPtr&data_ptr()const{return ptr;}};}
'''+lookup+r'''
static_assert(std::is_same_v<decltype(&xdna_allocation_of),XdnaAllocation*(*)(const c10::StorageImpl*)>);
int main(){XdnaAllocation valid{42},bad{41};
 const c10::StorageImpl good{{&XdnaAllocator::deleter,&valid}},wrong{{&XdnaAllocator::deleter,&bad}},other{{nullptr,&valid}},empty{{&XdnaAllocator::deleter,nullptr}};
 assert(xdna_allocation_of(&good)==&valid);
 assert(!xdna_allocation_of(nullptr) && !xdna_allocation_of(&wrong) && !xdna_allocation_of(&other) && !xdna_allocation_of(&empty));
}
''')
 def test_actual_admission_propagates_allocation_failure(self):
  planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text();start=planner.index('bool optimizer_writable(')
  admission=planner[start:planner.index('bool optimizer_param_ok(',start)]
  native=NATIVE.read_text();start=native.index('std::shared_ptr<const StateFieldValue> writable_state_field_input(')
  runtime=native[start:native.index('bool writable_state_tensor(',start)]
  self.compile_run(r'''
#include "step_graph.h"
#include <cassert>
#include <new>
#include <memory>
using step_graph::Tensor;using step_graph::contiguous;
namespace state_field_view {
struct View {static int failure;
 View(int64_t,int64_t,const std::vector<int64_t>&,const std::vector<int64_t>&){}
 void check_one_to_one()const {
  if(failure==1)throw std::invalid_argument("bad view");
  if(failure==2)throw std::overflow_error("view overflow");
  if(failure==3)throw std::bad_alloc();
 }
};int View::failure=0;}
'''+admission+r'''
namespace at {struct Shape {std::vector<int64_t>vec()const{return {1};}};
struct Tensor {int64_t storage_offset()const{return 0;}Shape sizes()const{return {};}Shape strides()const{return {};}};}
struct StateFieldValue {int64_t values=8;};
auto state_field_owner(const at::Tensor&){return std::make_shared<const StateFieldValue>();}
'''+runtime+r'''
int main(){Tensor t;t.dtype="BFloat16";t.field_root=step_graph::FieldRoot{8,0};at::Tensor actual;
 assert(optimizer_writable(t) && writable_state_field_input(actual));
 for(int failure:{1,2}){state_field_view::View::failure=failure;assert(!optimizer_writable(t) && !writable_state_field_input(actual));}
 state_field_view::View::failure=3;bool propagated=false;
 try{optimizer_writable(t);}catch(const std::bad_alloc&){propagated=true;}
 assert(propagated);propagated=false;
 try{writable_state_field_input(actual);}catch(const std::bad_alloc&){propagated=true;}
 assert(propagated);
}
''')

if __name__=='__main__':unittest.main()
