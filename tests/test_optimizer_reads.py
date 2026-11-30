"""Old lazy state readers finish before pending fills are dropped or state changes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerReadsTest(unittest.TestCase):
    def test_actual_preservation_keeps_pending_reads_until_saved_values_finish(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        begin = native.index("const at::Tensor& tensor_argument_at(")
        preserve = native[begin:native.index("\nbool prepare_state_gradient(", begin)]
        source = r'''
#include "optimizer_execution.h"
#include <array>
#include <cassert>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
struct Saved {int value=-1;};
struct Allocation {
  int state=0,host=-1,reads=0;
  std::function<void()> pending;
  std::vector<std::weak_ptr<Saved>> dependents;
};
namespace at {
struct Device {int code;int type() const{return code;}};
struct Tensor {
  Allocation* allocation=nullptr;bool cpu=false;
  bool defined() const{return allocation!=nullptr;}
  Device device() const{return {cpu?0:1};}
};
}
constexpr int kXdnaType=1;
namespace c10 {
struct IValue {
  std::variant<std::monostate,at::Tensor,std::vector<IValue>> data;
  IValue()=default;
  IValue(at::Tensor t):data(t){}
  IValue(std::vector<IValue> v):data(std::move(v)){}
  bool isList() const{return std::holds_alternative<std::vector<IValue>>(data);}
  const auto& toListRef() const{return std::get<std::vector<IValue>>(data);}
  bool isTensor() const{return std::holds_alternative<at::Tensor>(data);}
  const auto& toTensor() const{return std::get<at::Tensor>(data);}
};
}
namespace torch::jit {using Stack=std::vector<c10::IValue>;}
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("invalid planned path");}while(false)
bool gradient_claimed=false,fail_read=false;
Allocation* allocation_from_tensor(const at::Tensor& tensor){return tensor.allocation;}
using SavedValueFactory=std::function<at::Tensor(const at::Tensor&)>;
enum class ReadPreservation { AllReaders, DeviceOnly };
void materialize_dependents(Allocation* allocation,const SavedValueFactory&,ReadPreservation){
  auto deps=std::move(allocation->dependents);
  for(const auto& weak:deps)if(auto saved=weak.lock()){
    assert(!gradient_claimed && allocation->pending);
    allocation->pending();saved->value=allocation->host;
  }
}
''' + preserve + r'''
int main(){
  for(int mode=0;mode<4;++mode){
    std::array<Allocation,3> allocations;
    std::array<std::shared_ptr<Saved>,3> saved;
    for(size_t i=0;i<3;++i){
      auto* a=&allocations[i];a->state=10+i;
      a->pending=[a]{if(fail_read)throw std::runtime_error("saved read failed");a->host=a->state;++a->reads;};
      if(mode!=1){saved[i]=std::make_shared<Saved>();a->dependents.push_back(saved[i]);}
      if(mode==2)saved[i].reset();
    }
    at::Tensor p{&allocations[0]},m{&allocations[1]},v{&allocations[2]};
    fail_read=mode==3;bool failed=false;
    try{preserve_optimizer_writes({{0,{}},{1,{}},{2,{}}}, {c10::IValue(p),c10::IValue(m),c10::IValue(v)},0);}catch(const std::runtime_error&){failed=true;}
    assert(failed==(mode==3));
    if(failed){for(auto& a:allocations)assert(a.pending && a.state<20 && a.reads==0);continue;}
    gradient_claimed=true;
    for(auto& a:allocations){a.pending=nullptr;a.state=20;}
    for(size_t i=0;i<3;++i){
      if(mode==0)assert(saved[i]->value==10+int(i) && allocations[i].reads==1);
      else assert(allocations[i].reads==0);
    }
    gradient_claimed=false;
  }
  // Planned writes use their original argument/list paths, including aliases
  // and undefined/CPU tensors, before any filtering for host fallback.
  fail_read=false;
  std::array<Allocation,3> allocations;
  std::array<std::shared_ptr<Saved>,3> saved;
  for(size_t i=0;i<3;++i){
    auto* a=&allocations[i];a->state=30+i;
    a->pending=[a]{a->host=a->state;++a->reads;};
    saved[i]=std::make_shared<Saved>();a->dependents.push_back(saved[i]);
  }
  using V=c10::IValue;
  at::Tensor p{&allocations[0]},m{&allocations[1]},cpu{&allocations[2],true};
  torch::jit::Stack stack{V{},V{std::vector<V>{V{p},V{},V{std::vector<V>{V{m}}}}},V{cpu},V{at::Tensor{}}};
  const std::vector<step_graph::Argument> writes{{0,{0}},{0,{2,0}},{1,{}},{2,{}}};
  preserve_optimizer_writes(writes,stack,1);
  assert(saved[0]->value==30 && saved[1]->value==31 && saved[2]->value==-1);
  assert(allocations[0].reads==1 && allocations[1].reads==1 && allocations[2].reads==0);
  for(const auto bad:{step_graph::Argument{9,{}},{0,{9}},{0,{}},{2,{0}}}){
    bool failed=false;
    try{preserve_optimizer_writes({bad},stack,1);}catch(const std::runtime_error&){failed=true;}
    assert(failed);
  }
  bool failed=false;
  try{preserve_optimizer_writes({},stack,stack.size()+1);}catch(const std::runtime_error&){failed=true;}
  assert(failed);
  preserve_optimizer_writes({},stack,0);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_reads.cpp", Path(folder) / "optimizer_reads"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"), str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
