"""Planned input and write effects run before engine admission or CPU fallback."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerPreparationTest(unittest.TestCase):
    def test_actual_preparation_validates_binds_and_preserves_before_admission(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("const at::Tensor& tensor_argument_at(")
        paths = native[start:native.index("\nbool prepare_state_gradient(", start)] + '\n'
        start = native.index("optimizer_execution::BoundInvocation prepare_optimizer(")
        prepare = native[start:native.index("\n// _fused_adam_ /", start)]
        start = native.index("struct OptimizerNodeHandler {")
        execute = native[start:native.index("\nat::Tensor xdna_from_cpu(const at::Tensor& cpu);", start)]
        source = r'''
#include "optimizer_execution.h"
#include <atomic>
#include <cassert>
#include <functional>
#include <string>
std::vector<int> events;
namespace at {
struct Device {int code;int type() const{return code;}};
struct Tensor {
  int id=0;bool cpu=false;
  bool defined() const{return id!=0;}
  Device device() const{return {cpu?0:1};}
  bool is_same(const Tensor& other) const{return id==other.id && cpu==other.cpu;}
};
}
namespace c10 {
struct IValue {
  std::variant<std::monostate,at::Tensor,std::vector<IValue>> data;
  IValue()=default;IValue(at::Tensor t):data(t){};IValue(std::vector<IValue> v):data(std::move(v)){}
  bool isList() const{return std::holds_alternative<std::vector<IValue>>(data);}
  const auto& toListRef() const{return std::get<std::vector<IValue>>(data);}
  bool isTensor() const{return std::holds_alternative<at::Tensor>(data);}
  const auto& toTensor() const{return std::get<at::Tensor>(data);}
  std::vector<at::Tensor> toTensorVector() const{
    std::vector<at::Tensor> result;for(const auto& value:toListRef())result.push_back(value.toTensor());return result;
  }
};
struct Schema {
  std::string op="aten::_fused_adam_",overload;
  std::vector<int> args=std::vector<int>(15);
  const auto& name() const{return op;}
  const auto& overload_name() const{return overload;}
  const auto& arguments() const{return args;}
};
struct OperatorHandle {Schema value;const Schema& schema() const{return value;}};
}
namespace torch::jit {using Stack=std::vector<c10::IValue>;}
constexpr int kXdnaType=1;
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("invalid optimizer recipe");}while(false)
std::map<int,deferred_jobs::Inputs> inputs;
std::shared_ptr<const deferred_batches::Bound> bound_inputs;
bool fail_resolve=false,fail_bind=false,fail_read=false,engine_available=false;
int source_value=7,saved_value=-1;
int allocation_from_tensor(const at::Tensor& tensor){return tensor.id;}
deferred_jobs::Inputs pending_dw_inputs(const at::Tensor& tensor){events.push_back(10+tensor.id);return inputs.at(tensor.id);}
void ensure_host_current(const at::Tensor& tensor){events.push_back(20+tensor.id);if(fail_resolve)throw std::runtime_error("resolve");}
void bind_pending_dw_inputs(std::shared_ptr<const deferred_batches::Bound> bound){
  events.push_back(30);if(fail_bind)throw std::runtime_error("bind");bound_inputs=std::move(bound);
}
using SavedValueFactory=std::function<at::Tensor(const at::Tensor&)>;
enum class ReadPreservation { AllReaders, DeviceOnly };
void materialize_dependents(int allocation,const SavedValueFactory&,ReadPreservation mode){
  if(mode==ReadPreservation::DeviceOnly){assert(!bound_inputs);events.push_back(100+allocation);return;}
  events.push_back(40+allocation);assert(bound_inputs);
  if(fail_read)throw std::runtime_error("read");
  if(allocation==1)saved_value=source_value;
}
namespace program_selection {struct Program {};}
namespace adam_engine {
at::Tensor snapshot_state_field(const at::Tensor&,const std::shared_ptr<const program_selection::Program>&){return {};}
''' + paths + prepare + r'''
bool run_fused(const c10::OperatorHandle&,torch::jit::Stack* stack,const optimizer_execution::BoundInvocation& bound){
  events.push_back(50);assert(bound_inputs==bound.dw && saved_value==7);
  using D=deferred_batches::Disposition;
  assert(bound.dw->classify(9,0)==D::External);
  assert(bound.dw->classify(9,99)==D::Unrequested);
  source_value=8;
  if(engine_available)stack->clear();
  return engine_available;
}
}
std::atomic<uint64_t> g_planned_optimizer_executions{0},g_single_optimizer_executions{0};
void sync_host_threads(){events.push_back(1);}
void run_profiled_cpu_fallback(const c10::OperatorHandle&,torch::jit::Stack* stack){
  events.push_back(60);assert(saved_value==7);stack->clear();
}
''' + execute + r'''
int main(){
  using V=c10::IValue;using T=at::Tensor;
  c10::OperatorHandle op;
  auto stack=[] {
    torch::jit::Stack s(16); // The operator's arguments follow an unrelated stack value.
    s[1]=V{std::vector<V>{V{T{1}},V{T{2}}}};
    s[2]=V{std::vector<V>{V{T{3}},V{T{4}}}};
    s[3]=V{std::vector<V>{V{T{5}},V{T{6}}}};
    s[4]=V{std::vector<V>{V{T{7}},V{T{8}}}};
    s[6]=V{std::vector<V>{V{T{9,true}},V{T{10,true}}}};
    return s;
  };
  optimizer_execution::Invocation recipe;
  recipe.handler="optimizer.adam";
  recipe.gradients={{0,{1,{0}},optimizer_execution::ExternalGradient{}},
                    {1,{1,{1}},optimizer_execution::ExternalGradient{}}};
  recipe.writes={{0,{0}},{2,{0}},{3,{0}},{5,{0}}};
  inputs[3]=deferred_jobs::Known{{{0,9}}};inputs[4]=deferred_jobs::Opaque{};
  auto reset=[] {events.clear();bound_inputs.reset();source_value=7;saved_value=-1;};
  for(bool declared:{false,true})for(bool available:{false,true}){
    reset();engine_available=available;
    recipe.batches.clear();if(declared)recipe.batches.emplace("dw",deferred_batches::Demand({0,2},{0}));
    auto s=stack();execute_planned_optimizer(op,&s,recipe);
    assert(s.empty() && saved_value==7 && source_value==8);
    const std::vector<int> want=available?std::vector<int>{1,13,14,24,30,41,45,47,50}:
        std::vector<int>{1,13,14,24,30,41,45,47,50,60};
    assert(events==want);
    using D=deferred_batches::Disposition;
    assert(bound_inputs->classify(2,99)==(declared?D::Later:D::Unrequested));
  }
  // Coverage, exact paths and state identities must reject before any effects.
  reset();engine_available=true;
  recipe.preservation_program=std::make_shared<const program_selection::Program>();
  auto preserving=stack();execute_planned_optimizer(op,&preserving,recipe);
  assert((events==std::vector<int>{1,101,105,107,13,14,24,30,41,45,47,50}));
  recipe.preservation_program.reset();
  const auto initial=adam_layout::initial_state_layout(128,128,{1,2,2,4});
  auto read=[](size_t arg,size_t at){return step_graph::Read{{},{arg,{at}},std::nullopt};};
  const optimizer_execution::ParameterRequest parameter{0,{initial,{"test-profile",{"state"}}},{read(0,0),read(2,0),read(3,0)}};
  for(int invalid=0;invalid<10;++invalid){
    reset();auto bad=recipe;auto s=stack();auto wrong=op;
    if(invalid==0)bad.gradients.pop_back();
    if(invalid==1)bad.gradients[1].parameter=0;
    if(invalid==2)bad.gradients[0].argument={1,{1}};
    if(invalid==3)bad.writes.push_back({99,{}});
    if(invalid==4)bad.parameters={parameter,parameter};
    if(invalid==5){bad.parameters={parameter};bad.parameters[0].inputs.first_moment.argument={2,{1}};}
    if(invalid==6)s[4]=V{std::vector<V>{}};
    if(invalid==7)wrong.value.op="not.adam";
    if(invalid==8)s.clear();
    if(invalid==9)bad.writes.push_back({0,{99}});
    bool threw=false;try{execute_planned_optimizer(wrong,&s,bad);}catch(const std::exception&){threw=true;}
    assert(threw && events==std::vector<int>{1} && !bound_inputs && saved_value==-1 && source_value==7);
  }
  for(int failure=0;failure<3;++failure){
    reset();fail_resolve=failure==0;fail_bind=failure==1;fail_read=failure==2;
    auto s=stack();bool threw=false;try{execute_planned_optimizer(op,&s,recipe);}catch(const std::runtime_error&){threw=true;}
    assert(threw && source_value==7 && saved_value==-1);
    assert(std::find(events.begin(),events.end(),50)==events.end() && std::find(events.begin(),events.end(),60)==events.end());
  }
  assert(g_planned_optimizer_executions==5);
  bool threw=false;try{optimizer_execution::BoundInvocation bad{recipe,nullptr};}catch(const std::invalid_argument&){threw=true;}
  assert(threw);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_preparation.cpp", Path(folder) / "optimizer_preparation"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
