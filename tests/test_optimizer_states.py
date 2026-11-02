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
        start = native.index("void follow_parameter_layout(")
        state = native[start:native.index("// Consumers declare packing", start)]
        start = native.index("void apply_layout_demand(")
        packing = native[start:native.index("// The parameter's stream words", start)]
        source = r'''
#include "parameter_layout.h"
#include <atomic>
#include <cassert>
#include <memory>
#include <unordered_map>
#include <vector>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("state binding failed");}while(false)
namespace c10 {struct StorageImpl {};}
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
  std::array<int64_t,4> sizes{128,128,3,3};
  explicit Tensor(std::shared_ptr<c10::StorageImpl> p=std::make_shared<c10::StorageImpl>()):value(std::move(p)){}
  const Storage& storage() const{return value;}
  int dim() const{return 4;}
  int64_t size(size_t d) const{return sizes[d];}
};
}
using namespace adam_layout;
struct Conv3x3wPacked {int tag=0;};
struct Param {
  std::weak_ptr<c10::StorageImpl> owner,m_owner,v_owner;
  std::array<const c10::StorageImpl*,2> moment_storages{};
  int64_t cin=0,cout=0,chunks=0,f_s2=0,d_slot=kSlot,d_s2=0;
  uint64_t f_epoch=0;
  std::shared_ptr<Conv3x3wPacked> s;
  std::string key;
};
std::atomic<uint64_t> g_planned_optimizer_state_requests{0};
std::vector<std::weak_ptr<Conv3x3wPacked>> allocated;
bool fail_layout=false;
std::shared_ptr<Conv3x3wPacked> own_buffer(size_t){auto b=std::make_shared<Conv3x3wPacked>();allocated.push_back(b);return b;}
std::array<int64_t,4> stride2_tap_counts(){return {1,2,2,4};}
void apply_layout(Param& q,const StateLayout& layout){
  if(fail_layout)throw std::runtime_error("layout failed");q.key=layout.key;
}
''' + cache + state + packing + r'''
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
  auto& b=state_of(p,mb,vb,&initial);b.s->tag=22;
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
  at::Tensor mf,vf;auto& fresh=state_of(p,mf,vf);const auto active_mode=d.f_s2;
  parameter_layout::Demand combined;combined.require(parameter_layout::Forward{7});combined.require(parameter_layout::Dx{9,0});
  apply_layout_demand(fresh,combined);
  assert(fresh.f_s2==7 && fresh.d_slot==9 && fresh.d_s2==0 && find_param(p)==&d && d.f_s2==active_mode && d.d_slot==10 && d.d_s2==3);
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
  auto view=p;view.sizes[1]=256;assert(!find_param(view));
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
