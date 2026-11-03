"""Captured and single-op optimizer plans share immutable invocation binding."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerBindingTest(unittest.TestCase):
    def test_actual_binding_keeps_versions_scope_empty_selection_and_origin(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/step_planner.inc").read_text()
        start = native.index("struct DeferredProducer {")
        binding = native[start:native.index("struct Plan {", start)]
        source = r'''
#include "optimizer_execution.h"
#include <cassert>
''' + binding + r'''
int main(){
  using namespace optimizer_execution;using D=deferred_batches::Disposition;
  const auto initial=adam_layout::initial_state_layout(128,128,{1,2,2,4});
  auto read=[](size_t arg,std::optional<size_t> writer){
    step_graph::Tensor view;view.sid=int64_t(arg);view.sizes={128,128,3,3};view.strides={1152,9,3,1};
    return step_graph::Read{view,{arg,{0}},writer};
  };
  OptimizerStep step{3,{{0,{initial,{"test-profile",{"state"}}},{read(0,0),read(2,2),read(3,std::nullopt)}}},{{"dw",{0}}},"optimizer.adam",
    {{0,{0}},{2,{0}},{3,{0}}},{{0,{1,{0}},DwGradient{0}},{1,{1,{1}},ValueGradient{2}},{2,{1,{2}},ExternalGradient{}}}};
  const std::vector<DeferredProducer> producers{{0,"dw"},{1,"other"},{2,"dw"}};
  const std::vector<uint64_t> sequences{0,17,41,99};
  const auto bound=bind_optimizer(step,producers,[&](size_t i){return sequences.at(i);},nullptr,Origin::Captured);
  assert(bound.origin==Origin::Captured && bound.handler=="optimizer.adam" && bound.parameters.size()==1);
  assert(bound.parameters[0].initial.recipe.key==initial.key && bound.parameters[0].initial.needs.profile=="test-profile");
  assert(bound.parameters[0].inputs.parameter.producer==0 && bound.parameters[0].inputs.first_moment.producer==41);
  assert(!bound.parameters[0].inputs.second_moment.producer);
  assert(std::get<DwGradient>(bound.gradients[0].source).producer==0 && std::get<ValueGradient>(bound.gradients[1].source).producer==41);
  assert(std::holds_alternative<ExternalGradient>(bound.gradients[2].source));
  assert(bound.batch("dw")->classify(0)==D::Planned && bound.batch("dw")->classify(41)==D::Later);
  assert(bound.batch("dw")->classify(17)==D::External && !bound.batch("other"));
  assert(step.parameters[0].inputs.first_moment.producer==2 && std::get<ValueGradient>(step.gradients[1].source).producer==2);
  step.parameters[0].inputs.parameter.view.offset=9;step.writes.clear();step.gradients.clear();
  assert(bound.parameters[0].inputs.parameter.view.offset==0 && bound.writes.size()==3 && bound.gradients.size()==3);
  step.parameters.clear();step.batches={{"dw",{}}};
  step.gradients={{0,{1,{0}},ExternalGradient{}}};size_t lookups=0;
  const auto single=bind_optimizer(step,{},[&](size_t)->uint64_t{++lookups;throw std::out_of_range("no writer");},nullptr,Origin::SingleOp);
  assert(lookups==0 && single.parameters.empty() && single.origin==Origin::SingleOp);
  assert(single.batch("dw")->classify(0)==D::External && single.gradients.size()==1);
  deferred_batches::Bound external(*single.batch("dw"),{0});
  assert(external.classify(99,0)==D::External && external.classify(99,1)==D::Unrequested);
  step.batches={{"dw",{1}}};bool rejected=false;
  try{bind_optimizer(step,producers,[&](size_t i){return sequences.at(i);},nullptr,Origin::Captured);}
  catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  step.batches.clear();step.gradients={{0,{1,{0}},DwGradient{99}}};rejected=false;
  try{bind_optimizer(step,{},[&](size_t i){return sequences.at(i);},nullptr,Origin::Captured);}
  catch(const std::out_of_range&){rejected=true;}assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_binding.cpp", Path(folder) / "optimizer_binding"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
