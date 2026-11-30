"""Optimizer contexts own independent moments and stable parameter-state bindings."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerStatesTest(unittest.TestCase):
    def test_actual_cache_context_identity_lifetimes_and_layout_inheritance(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("struct ParameterStates {")
        cache = native[start:native.index("// A buffer the parameter owns", start)]
        start = native.index("void apply_layout(Param&")
        allocate = native[start:native.index("// Layout requests belong", start)]
        allocate = allocate.replace("void apply_layout(", "void allocate_layout(", 1)
        start = native.index("void follow_parameter_layout(")
        state = native[start:native.index("// Consumers declare packing", start)]
        start = native.index("void apply_layout_demand(")
        packing = native[start:native.index("void request_layout(", start)]
        for marker in ("void request_layout(const at::Tensor& weight, const parameter_layout::Packing& packing)",
                       "void request_layout(const at::Tensor& weight, const parameter_layout::Request& request)",
                       "std::optional<parameter_layout::Demand> boundary_layout(",
                       "std::string state_selection_key(const at::Tensor& tensor) {",
                       "bool packed_current("):
            start = native.index(marker)
            packing += native[start:native.index("\n}\n", start) + len("\n}\n")]
        start = native.index("std::shared_ptr<const allocation_version::Identity> allocation_identity(")
        versions = native[start:native.index("// Prerequisite inspection", start)]
        source = r'''
#include "parameter_layout.h"
#include "allocation_version.h"
#include "step_graph.h"
#include <atomic>
#include <cassert>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("state binding failed");}while(false)
namespace c10 {
struct StorageImpl {};
template<class T> using intrusive_ptr=std::shared_ptr<T>;
template<class T> using weak_intrusive_ptr=std::weak_ptr<T>;
struct IntArrayRef {
  const int64_t* data;size_t count;
  template<class T> explicit IntArrayRef(const T& values):data(values.data()),count(values.size()){}
  bool operator==(const IntArrayRef& b) const{return count==b.count && std::equal(data,data+count,b.data);}
  const int64_t* begin() const{return data;}
  const int64_t* end() const{return data+count;}
};
const char* toString(int){return "BFloat16";}
}
constexpr int kXdnaType=1;
struct XdnaAllocation {
  std::atomic<uint64_t> write_epoch{0};std::mutex virtual_mutex;
  std::shared_ptr<const allocation_version::Identity> identity;
};
std::unordered_map<c10::StorageImpl*,XdnaAllocation*> allocations;
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage){auto it=allocations.find(storage);return it==allocations.end()?nullptr:it->second;}
// No extracted code or test body ever stores a StateFieldValue, so a field
// root can never resolve here (matching the real lookup on these inputs).
std::optional<step_graph::FieldRoot> field_root_metadata(const c10::StorageImpl*) { return std::nullopt; }

namespace at {
struct Storage {
  c10::StorageImpl* identity;
  std::shared_ptr<c10::StorageImpl> owner;
  explicit Storage(std::shared_ptr<c10::StorageImpl> p):identity(p.get()),owner(std::move(p)){}
  c10::StorageImpl* unsafeGetStorageImpl() const{return identity;}
  auto getWeakStorageImpl() const{return std::weak_ptr<c10::StorageImpl>(owner);}
};
struct Tensor {
  Storage value;
  std::array<int64_t,4> dimensions{128,128,3,3},steps{1152,9,3,1};
  int64_t offset=0;
  bool defined() const{return bool(value.owner);}
  struct Device {int type() const{return kXdnaType;}};
  Device device() const{return {};}
  int scalar_type() const{return 1;}
  int64_t storage_offset() const{return offset;}
  c10::IntArrayRef sizes() const{return c10::IntArrayRef(dimensions);}
  c10::IntArrayRef strides() const{return c10::IntArrayRef(steps);}
  explicit Tensor(std::shared_ptr<c10::StorageImpl> p=std::make_shared<c10::StorageImpl>()):value(std::move(p)){}
  const Storage& storage() const{return value;}
  int dim() const{return 4;}
  int64_t size(size_t d) const{return dimensions[d];}
};
}
XdnaAllocation* allocation_from_tensor(const at::Tensor& tensor){
  auto* a=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if(!a)throw std::runtime_error("missing fake allocation");return a;
}
using namespace adam_layout;
struct Conv3x3wPacked {int tag=0;size_t bytes=0;};
struct Param {
  std::weak_ptr<c10::StorageImpl> m_owner,v_owner;
  std::array<const c10::StorageImpl*,2> moment_storages{};
  int64_t cin=0,cout=0,chunks=0,f_s2=0,d_slot=kSlot,d_s2=0,f_obs=0,d_obs=0;
  uint64_t f_epoch=0;
  std::shared_ptr<Conv3x3wPacked> s,p,f,d;
  std::vector<std::shared_ptr<Conv3x3wPacked>> f_views,d_views;
  std::string key,args,selection_key;
  std::array<std::optional<allocation_version::Stamp>,3> pmv;
};
std::atomic<uint64_t> g_planned_optimizer_state_requests{0};
std::vector<std::weak_ptr<Conv3x3wPacked>> allocated;
bool fail_layout=false;size_t layout_calls=0;
std::shared_ptr<Conv3x3wPacked> own_buffer(size_t bytes){auto b=std::make_shared<Conv3x3wPacked>();b->bytes=bytes;allocated.push_back(b);return b;}
std::array<int64_t,4> stride2_tap_counts(){return {1,2,2,4};}
std::string state_selection_key(const at::Tensor& tensor);
''' + allocate + r'''
void apply_layout(Param& q,const StateLayout& layout){
  if(fail_layout)throw std::runtime_error("layout failed");++layout_calls;allocate_layout(q,layout);
}
''' + versions + cache + state + packing + r'''
int main(){
  at::Tensor p,ma,va,mb,vb;
  const auto initial=initial_state_layout(128,128,stride2_tap_counts());
  auto& a=state_of(p,ma,va,&initial);a.s->tag=11;
  assert(!find_param(p) && params().at(p.storage().unsafeGetStorageImpl()).states.size()==1);
  activate_param(p,a);assert(find_param(p)==&a);
  a.f_s2=3;a.d_slot=9;a.d_s2=2;a.f_epoch=7;
  size_t count=allocated.size();
  assert(&state_of(p,ma,va,&initial)==&a && allocated.size()==count && a.f_epoch==7 && a.f_s2==3);
  assert(g_planned_optimizer_state_requests==2);
  count=allocated.size();const auto inherited_calls=layout_calls;
  auto& b=state_of(p,mb,vb,&initial);b.s->tag=22;
  assert(allocated.size()==count+4 && layout_calls==inherited_calls+1);
  const auto inherited=state_layout(128,128,3,9,2,stride2_tap_counts());
  assert(b.f->bytes==inherited.forward_bytes && b.d->bytes==inherited.dx_bytes && b.p->bytes==inherited.parameter_bytes);
  assert(&a!=&b && a.s!=b.s && a.s->tag==11 && find_param(p)==&a);
  assert(b.f_s2==3 && b.d_slot==9 && b.d_s2==2);
  activate_param(p,b);assert(find_param(p)==&b);
  b.f_s2=7;b.d_s2=1;
  fail_layout=true;bool failed=false;
  try{state_of(p,ma,va);}catch(const std::runtime_error&){failed=true;}
  assert(failed && a.f_s2==3 && a.d_s2==2 && a.f_epoch==0 && find_param(p)==&b);
  fail_layout=false;
  assert(&state_of(p,ma,va)==&a && a.f_s2==7 && a.d_s2==1 && a.s->tag==11 && find_param(p)==&b);
  auto bad=initial;bad.cin=256;failed=false;
  try{state_of(p,ma,va,&bad);}catch(const std::runtime_error&){failed=true;}
  assert(failed && g_planned_optimizer_state_requests==3);
  // An allocation/layout failure must not publish a half-built context.
  at::Tensor mc,vc;auto& group=params().at(p.storage().unsafeGetStorageImpl());
  count=group.states.size();fail_layout=true;failed=false;
  try{state_of(p,mc,vc);}catch(const std::runtime_error&){failed=true;}
  assert(failed && group.states.size()==count && allocated.back().expired() && find_param(p)==&b);
  fail_layout=false;
  // Reused moment addresses have different weak owners and cannot take old state.
  auto slot=std::make_unique<c10::StorageImpl>();
  at::Tensor old_m(std::shared_ptr<c10::StorageImpl>(slot.get(),[](auto*){})),cv;
  auto& c=state_of(p,old_m,cv);c.s->tag=33;activate_param(p,c);
  auto saved=c.s;std::weak_ptr<Conv3x3wPacked> old_state=saved;
  old_m.value.owner.reset();
  at::Tensor new_m(std::shared_ptr<c10::StorageImpl>(slot.get(),[](auto*){}));
  auto& d=state_of(p,new_m,cv);
  assert(&d!=&c && d.s!=saved && find_param(p)==&c);
  count=group.states.size();activate_param(p,d);
  assert(group.states.size()==count-1 && find_param(p)==&d && saved->tag==33);
  saved.reset();assert(old_state.expired());
  // The common consumer request preserves the other direction and publishes only on success.
  at::Tensor absent;count=params().size();
  request_layout(absent,parameter_layout::Forward{0});assert(params().size()==count);
  auto* current=find_param(p);assert(current==&d);
  const auto old_slot=current->d_slot,old_phase=current->d_s2;
  request_layout(p,parameter_layout::Forward{1});
  assert(current->f_s2==1 && current->d_slot==old_slot && current->d_s2==old_phase);
  current->f_epoch=19;request_layout(p,parameter_layout::Forward{1});assert(current->f_epoch==19);
  fail_layout=true;failed=false;
  try{request_layout(p,parameter_layout::Dx{10,3});}catch(const std::runtime_error&){failed=true;}
  assert(failed && current->f_s2==1 && current->d_slot==old_slot && current->d_s2==old_phase && current->f_epoch==0);
  fail_layout=false;request_layout(p,parameter_layout::Dx{10,3});
  assert(current->f_s2==1 && current->d_slot==10 && current->d_s2==3 && find_param(p)==&d);
  // A fresh inactive context can consume both directions without mutating the active one.
  at::Tensor mf,vf;const auto active_mode=d.f_s2;
  parameter_layout::Demand combined;combined.require(parameter_layout::Forward{7});combined.require(parameter_layout::Dx{9,0});
  count=allocated.size();const auto before_layout=layout_calls;
  auto& fresh=state_of(p,mf,vf,&initial,&combined);
  apply_layout_demand(fresh,combined); // The caller's existing use-point application is now a no-op.
  assert(allocated.size()==count+4 && layout_calls==before_layout+1);
  assert(fresh.f_s2==7 && fresh.d_slot==9 && fresh.d_s2==0 && find_param(p)==&d && d.f_s2==active_mode && d.d_slot==10 && d.d_s2==3);
  // Fresh contexts allocate only final S/F/D/P, including partial inherited demands.
  for(int direction=0;direction<3;++direction){
    at::Tensor mm,vv;parameter_layout::Demand demand;
    if(direction!=1)demand.require(parameter_layout::Forward{7});
    if(direction!=0)demand.require(parameter_layout::Dx{9,0});
    count=allocated.size();const auto calls=layout_calls;
    auto& q=state_of(p,mm,vv,&initial,&demand);
    const auto expected=state_layout(128,128,direction==1?d.f_s2:7,direction==0?d.d_slot:9,
                                     direction==0?d.d_s2:0,stride2_tap_counts());
    assert(allocated.size()==count+4 && layout_calls==calls+1);
    assert(q.s->bytes==expected.state_bytes && q.f->bytes==expected.forward_bytes && q.d->bytes==expected.dx_bytes);
    assert(q.p->bytes==expected.parameter_bytes && q.key==expected.key && q.args==expected.args && find_param(p)==&d);
  }
  for(int64_t forward:{0,3,7})for(int64_t slot:{9,10})for(int64_t phase:{0,2}){
    at::Tensor independent,mm,vv;parameter_layout::Demand demand;
    demand.require(parameter_layout::Forward{forward});demand.require(parameter_layout::Dx{slot,phase});
    count=allocated.size();const auto calls=layout_calls;
    auto& q=state_of(independent,mm,vv,&initial,&demand);
    const auto expected=state_layout(128,128,forward,slot,phase,stride2_tap_counts());
    assert(allocated.size()==count+4 && layout_calls==calls+1 && !find_param(independent));
    assert(q.f_s2==forward && q.d_slot==slot && q.d_s2==phase && q.f_epoch==0);
    assert(q.s->bytes==expected.state_bytes && q.f->bytes==expected.forward_bytes && q.d->bytes==expected.dx_bytes);
    assert(q.p->bytes==expected.parameter_bytes && q.key==expected.key && q.args==expected.args);
    parameter_layout::Demand invalid;invalid.require(parameter_layout::Dx{8,0});
    at::Tensor bad_m,bad_v;count=allocated.size();const auto states=params().at(independent.value.identity).states.size();
    bool rejected=false;try{state_of(independent,bad_m,bad_v,&initial,&invalid);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected && allocated.size()==count && params().at(independent.value.identity).states.size()==states);
  }
  // A dead parameter at the same address cannot inherit contexts or packs.
  auto pslot=std::make_unique<c10::StorageImpl>();
  at::Tensor old_p(std::shared_ptr<c10::StorageImpl>(pslot.get(),[](auto*){})),mx,vx;
  auto& x=state_of(old_p,mx,vx);activate_param(old_p,x);
  saved=x.s;std::weak_ptr<Conv3x3wPacked> x_state=saved;
  old_p.value.owner.reset();
  at::Tensor new_p(std::shared_ptr<c10::StorageImpl>(pslot.get(),[](auto*){}));
  assert(!find_param(new_p) && !x_state.expired());
  auto& y=state_of(new_p,mx,vx);assert(y.s!=saved && !find_param(new_p));activate_param(new_p,y);
  assert(find_param(new_p)==&y);saved.reset();assert(x_state.expired());
  failed=false;
  try{activate_param(new_p,a);}catch(const std::runtime_error&){failed=true;}
  assert(failed && find_param(new_p)==&y);
  auto view=p;view.dimensions[1]=256;assert(!find_param(view));
  // Boundary declarations exist WITHOUT optimizer state, and do not retain the parameter.
  auto boundary_slot=std::make_unique<c10::StorageImpl>();
  at::Tensor boundary_p(std::shared_ptr<c10::StorageImpl>(boundary_slot.get(),[](auto*){}));
  XdnaAllocation memory;allocations[boundary_p.value.identity]=&memory;
  step_graph::Value value;value.kind=step_graph::Value::Tensor_;
  value.t.sid=100;value.t.sizes={128,128,3,3};value.t.strides={1152,9,3,1};value.t.dtype="BFloat16";
  step_graph::Graph graph(1);graph[0].args={step_graph::Value{},value};const auto flow=step_graph::trace(graph);
  const auto forward=parameter_layout::forward(flow,{0,1},true,true,false);
  count=allocated.size();request_layout(boundary_p,forward);
  assert(!find_param(boundary_p) && allocated.size()==count && parameter_states(boundary_p).states.empty());
  auto other_scope=value.t;other_scope.sid=999;other_scope.pending=true;
  auto demand=boundary_layout(boundary_p,other_scope);assert(demand && demand->forward->stride2==3);
  request_layout(boundary_p,parameter_layout::dense_dx(flow,{0,1},false));
  demand=boundary_layout(boundary_p,other_scope);assert(demand && demand->forward && demand->dx->slot==9);
  ++memory.write_epoch;assert(!boundary_layout(boundary_p,other_scope));
  request_layout(boundary_p,parameter_layout::dense_dx(flow,{0,1},true));
  demand=boundary_layout(boundary_p,other_scope);assert(demand && !demand->forward && demand->dx->slot==10);
  boundary_p.offset=1;assert(!boundary_layout(boundary_p,other_scope));boundary_p.offset=0;
  auto wrong=value.t;wrong.strides[0]++;assert(!boundary_layout(boundary_p,wrong));
  // An allocation can change while the storage owner, epoch and view stay equal.
  request_layout(boundary_p,forward);assert(boundary_layout(boundary_p,other_scope)->forward);
  XdnaAllocation next_memory;next_memory.write_epoch=memory.write_epoch.load();
  allocations[boundary_p.value.identity]=&next_memory;assert(!boundary_layout(boundary_p,other_scope));
  request_layout(boundary_p,parameter_layout::dense_dx(flow,{0,1},false));
  demand=boundary_layout(boundary_p,other_scope);assert(demand && !demand->forward && demand->dx->slot==9);
  // Even reuse of the allocation object's address gets a different generation.
  next_memory.identity.reset();assert(!boundary_layout(boundary_p,other_scope));
  request_layout(boundary_p,forward);assert(boundary_layout(boundary_p,other_scope)->forward->stride2==3);
  const auto key=boundary_p.value.identity;std::weak_ptr<c10::StorageImpl> old_owner=boundary_p.value.owner;
  boundary_p.value.owner.reset();assert(old_owner.expired());
  // Same address with a new ownership generation cannot inherit the boundary.
  auto replacement=std::shared_ptr<c10::StorageImpl>(key,[](auto*){});at::Tensor reused(replacement);
  assert(!boundary_layout(reused,other_scope));
  assert(!parameter_states(reused).packing && !find_param(reused));
  request_layout(reused,forward);assert(boundary_layout(reused,other_scope));
  allocations.erase(key);assert(!boundary_layout(reused,other_scope));
  // The old packed-current guard accepted replacement bytes with an equal epoch.
  XdnaAllocation original,replacement_allocation;original.write_epoch=7;replacement_allocation.write_epoch=7;
  allocations[p.value.identity]=&original;d.pmv[0]=allocation_stamp(original);d.f_epoch=7;
  assert(packed_current(d,p));allocations[p.value.identity]=&replacement_allocation;
  assert(!packed_current(d,p));
  // Pointer reuse alone cannot make P/M/V or G versions equal either.
  d.pmv[0]=allocation_stamp(replacement_allocation);assert(packed_current(d,p));
  auto gradient=d.pmv[0];replacement_allocation.identity.reset();
  assert(!packed_current(d,p) && !allocation_matches(gradient,replacement_allocation));
  const auto current_stamp=allocation_stamp(replacement_allocation);
  assert(!allocation_matches(gradient,replacement_allocation));
  d.pmv[0]=current_stamp;assert(packed_current(d,p));d.f_epoch=0;assert(!packed_current(d,p));
  d.f_epoch=7;++replacement_allocation.write_epoch;assert(!packed_current(d,p));
  // Epoch zero is a valid known version, but unknown/expired stamps never match.
  replacement_allocation.write_epoch=0;std::optional<allocation_version::Stamp> zero=allocation_stamp(replacement_allocation);
  assert(allocation_matches(zero,replacement_allocation));
  assert(!allocation_matches(std::nullopt,replacement_allocation));
  replacement_allocation.identity.reset();assert(zero->identity.expired() && !allocation_matches(zero,replacement_allocation));
  bool invalid=false;try{allocation_version::Stamp bad({},0);}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
  params().clear();
  for(const auto& buffer:allocated)assert(buffer.expired());
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_states.cpp", Path(folder) / "optimizer_states"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-omit-frame-pointer", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
