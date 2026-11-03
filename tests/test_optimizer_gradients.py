"""Gradient provenance separates direct dW, finished values and external inputs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from xdna_train._designs.program_catalogue import catalogue


class OptimizerGradientsTest(unittest.TestCase):
    def test_sources_output_roles_mutations_and_state_job_origins(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "optimizer_execution.h"
#include <cassert>
#include <type_traits>
using namespace step_graph;
Value tensor(int sid){Value v;v.kind=Value::Tensor_;v.t.sid=sid;v.t.sizes={128,128,3,3};
  v.t.strides={1152,9,3,1};v.t.dtype="BFloat16";return v;}
Value list(std::vector<Value> values){Value v;v.kind=Value::List;v.list=std::move(values);return v;}
int main(){
  using namespace optimizer_execution;
  program_stream::Catalogue programs;
SETUP
  programs.validate();
  Graph graph(4);
  graph[0].out={tensor(11).t,tensor(10).t,tensor(40).t};
  graph[1].args={list({tensor(20),tensor(21)}),list({tensor(10),tensor(11),tensor(30)}),
                 list({tensor(40),tensor(41)}),list({tensor(50),tensor(51)})};
  graph[2].args={tensor(10)};graph[2].writes={0};
  graph[3].args={list({tensor(20)}),list({tensor(10)})};
  auto flow=trace(graph);
  auto declared=[](size_t node)->std::optional<size_t>{return node==0?std::optional<size_t>{1}:std::nullopt;};
  const auto initial=adam_layout::initial_state_layout(128,128,{1,2,2,4});
  const auto required=require_state(initial,programs);
  assert(required.needs.profile==programs.target+"/"+programs.profile && required.needs.capabilities==std::set<std::string>{programs.engine_of.at("adam")});
  static_assert(!std::is_constructible_v<ParameterRequest,size_t,adam_layout::StateLayout,StateInputs>);
  static_assert(!std::is_constructible_v<ParameterRequest,size_t,adam_layout::StateLayout>);
  const auto first=state_request(0,required,flow,1,{0,{0}},{2,{0}},{3,{0}});
  const auto second=state_request(1,required,flow,1,{0,{1}},{2,{1}},{3,{1}});
  const std::vector<ParameterRequest> requests{first,second};
  assert(parameter_request(requests,0)==&requests[0] && parameter_request(requests,1)==&requests[1]);
  assert(!parameter_request(requests,2) && !parameter_request(requests,4) && !parameter_request({},0));
  assert(first.initial.recipe.key==initial.key && first.initial.needs.capabilities==required.needs.capabilities && first.inputs.parameter.view.sid==20);
  assert(first.inputs.first_moment.view.sid==40 && first.inputs.first_moment.producer==0);
  assert(first.inputs.second_moment.argument.index==3 && first.inputs.second_moment.argument.elements==std::vector<size_t>{0});
  bool missing=false;
  try{state_request(0,required,flow,1,{0,{0}},{2,{9}},{3,{0}});}catch(const std::invalid_argument&){missing=true;}
  assert(missing);
  auto altered=flow;altered.reads[1][5].view.sid=999;
  assert(first.inputs.first_moment.view.sid==40 && first.inputs.first_moment.view.sizes==std::vector<int64_t>({128,128,3,3}));
  const auto dw=gradient_source(flow,1,{1,{0}},declared);
  const auto wrong_slot=gradient_source(flow,1,{1,{1}},declared);
  const auto external=gradient_source(flow,1,{1,{2}},declared);
  const auto mutated=gradient_source(flow,3,{1,{0}},declared);
  assert(std::get<DwGradient>(dw).producer==0 && std::get<ValueGradient>(wrong_slot).producer==0);
  assert(std::holds_alternative<ExternalGradient>(external) && std::get<ValueGradient>(mutated).producer==2);
  // Changing only an engine's declared output slot changes direct-read permission.
  auto output_zero=[](size_t)->std::optional<size_t>{return 0;};
  assert(std::holds_alternative<ValueGradient>(gradient_source(flow,1,{1,{0}},output_zero)));
  assert(std::holds_alternative<DwGradient>(gradient_source(flow,1,{1,{1}},output_zero)));
  // Ambiguous same-storage outputs are not silently treated as one dW value.
  graph[0].out[0]=tensor(10).t;auto ambiguous=trace(graph);
  assert(std::holds_alternative<ValueGradient>(gradient_source(ambiguous,1,{1,{0}},declared)));
  bool rejected=false;
  try{gradient_source(flow,1,{1,{8}},declared);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected);
  auto malformed=flow;malformed.reads[1][2].producer=999;
  rejected=false;
  try{gradient_source(malformed,1,{1,{0}},declared);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected);
  const std::vector<Gradient> gradients{{0,{1,{0}},dw},{2,{1,{2}},external}};
  assert(gradient_request(gradients,0)==&gradients[0] && gradient_request(gradients,2)==&gradients[1]);
  assert(!gradient_request(gradients,1) && !gradient_request({},0));
  const deferred_jobs::Inputs known=deferred_jobs::Known{{{0,0},{8,std::nullopt}}};
  assert(permits_state_gradient(dw,known,0));
  assert(!permits_state_gradient(DwGradient{1},known,0) && !permits_state_gradient(dw,known,8));
  assert(!permits_state_gradient(mutated,known,0) && !permits_state_gradient(wrong_slot,known,0));
  assert(permits_state_gradient(external,known,0) && permits_state_gradient(external,known,8));
  assert(!permits_state_gradient(external,known,9) && !permits_state_gradient(dw,deferred_jobs::Opaque{},0));
  assert(!permits_state_gradient(external,deferred_jobs::Known{},0));
}
'''.replace('SETUP', catalogue_setup(catalogue(), 'programs'))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_gradients.cpp", Path(folder) / "optimizer_gradients"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
