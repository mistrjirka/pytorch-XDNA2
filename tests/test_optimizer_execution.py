"""Scheduled optimizer execution owns selection and never redispatches leftovers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerExecutionTest(unittest.TestCase):
    def test_actual_node_executor_uses_explicit_invocation_and_filtered_fallback(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        begin = native.index("void execute_planned_optimizer(")
        execute = native[begin:native.index("\nat::Tensor xdna_from_cpu(const at::Tensor& cpu);", begin)]
        source = r'''
#include "optimizer_execution.h"
#include <atomic>
#include <cassert>
#include <functional>
#include <stdexcept>
namespace c10 {struct OperatorHandle {};}
namespace torch::jit {using Stack=std::vector<int>;}
std::atomic<uint64_t> g_planned_optimizer_executions{0},g_single_optimizer_executions{0};
std::vector<int> events,stepped,fallback;
int failure=0;
void sync_host_threads(){events.push_back(1);}
struct Handler {
  optimizer_execution::BoundInvocation (*prepare)(const c10::OperatorHandle&,torch::jit::Stack*,const optimizer_execution::Invocation&);
  bool (*run)(const c10::OperatorHandle&,torch::jit::Stack*,const optimizer_execution::BoundInvocation&);
};
optimizer_execution::BoundInvocation prepare(const c10::OperatorHandle&,torch::jit::Stack*,const optimizer_execution::Invocation& invocation){
  events.push_back(8);if(failure==3)throw std::runtime_error("preparation failed");
  return {invocation,std::make_shared<const deferred_batches::Bound>(*invocation.batch("dw"),std::vector<uint64_t>{9})};
}
bool engine(const c10::OperatorHandle&,torch::jit::Stack* stack,const optimizer_execution::BoundInvocation& bound){
  const auto& invocation=bound.recipe;
  events.push_back(2);if(failure==1)throw std::runtime_error("engine failed");
  assert(invocation.batch("dw") && !invocation.batch("missing"));
  using D=deferred_batches::Disposition;
  assert(invocation.batch("dw")->classify(0)==D::Planned && invocation.batch("dw")->classify(2)==D::Later);
  torch::jit::Stack rest;
  for(size_t i=0;i<stack->size();++i){
    if(optimizer_execution::parameter_request(invocation.parameters,i))stepped.push_back((*stack)[i]);
    else rest.push_back((*stack)[i]);
  }
  *stack=std::move(rest);return stack->empty();
}
bool alternate(const c10::OperatorHandle& op,torch::jit::Stack* stack,const optimizer_execution::BoundInvocation& bound){
  events.push_back(7);return engine(op,stack,bound);
}
const std::map<std::string,Handler>& optimizer_node_handlers(){
  static const std::map<std::string,Handler> handlers{{"first",{prepare,engine}},{"alternate",{prepare,alternate}}};
  return handlers;
}
void run_profiled_cpu_fallback(const c10::OperatorHandle&,torch::jit::Stack* stack){
  events.push_back(3);fallback=*stack;
  if(failure==2)throw std::runtime_error("fallback failed");
  stack->clear();
}
''' + execute + r'''
int main(){
  const auto state=adam_layout::initial_state_layout(128,128,{1,2,2,4});
  auto read=[](size_t argument,size_t index){
    step_graph::Tensor view;view.sid=int64_t(argument*10+index);
    view.sizes={128,128,3,3};view.strides={1152,9,3,1};view.dtype="BFloat16";
    return step_graph::Read{view,{argument,{index}},std::nullopt};
  };
  auto request=[&](size_t index){return optimizer_execution::ParameterRequest{index,{state,{"test-profile",{"state"}}},
      {read(0,index),read(2,index),read(3,index)}};};
  optimizer_execution::Invocation invocation{"first",{},{{"dw",deferred_batches::Demand({0,2},{0})}}};
  const c10::OperatorHandle op;
  for(int mode=0;mode<3;++mode){
    events.clear();stepped.clear();fallback.clear();
    invocation.parameters.clear();
    if(mode==1)invocation.parameters={request(0),request(2)};
    if(mode==2)invocation.parameters={request(0),request(1),request(2)};
    torch::jit::Stack stack{10,11,12};execute_planned_optimizer(op,&stack,invocation);
    assert(stack.empty());
    if(mode==0)assert(stepped.empty() && (fallback==std::vector<int>{10,11,12}));
    if(mode==1)assert((stepped==std::vector<int>{10,12}) && (fallback==std::vector<int>{11}));
    if(mode==2)assert((stepped==std::vector<int>{10,11,12}) && fallback.empty());
    assert(events==(mode==2?std::vector<int>{1,8,2}:std::vector<int>{1,8,2,3}));
  }
  assert(g_planned_optimizer_executions==3);
  invocation.parameters.clear();invocation.handler="alternate";events.clear();
  torch::jit::Stack stack{4};execute_planned_optimizer(op,&stack,invocation);
  assert((events==std::vector<int>{1,8,7,2,3}) && stack.empty());
  invocation.handler="first";
  invocation.origin=optimizer_execution::Origin::SingleOp;events.clear();stack={4};
  execute_planned_optimizer(op,&stack,invocation);
  assert(g_planned_optimizer_executions==4 && g_single_optimizer_executions==1);
  invocation.origin=optimizer_execution::Origin::Captured;
  for(failure=1;failure<=3;++failure){
    events.clear();stack={4};bool threw=false;
    try{execute_planned_optimizer(op,&stack,invocation);}catch(const std::runtime_error&){threw=true;}
    assert(threw && g_planned_optimizer_executions==4);
    assert(events==(failure==3?std::vector<int>{1,8}:failure==1?std::vector<int>{1,8,2}:std::vector<int>{1,8,2,3}));
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_execution.cpp", Path(folder) / "optimizer_execution"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
