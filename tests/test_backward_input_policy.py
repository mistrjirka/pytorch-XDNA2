"""The planner declares identity prologues before local source projection.

An epilogue stage zeroes the padding rows of every finished tensor it reads
(its primary Read or a non-local extra): NPU rows of an earlier stage hold
junk there, and a prologue lets the stage read them in place.  A local extra
needs it only from a non-epilogue producer."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class BackwardInputPolicyTest(unittest.TestCase):
    def test_actual_adapter_preserves_local_extra_policy_and_cached_recipes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        planner = (root / "xdna_train/_native/step_planner.inc").read_text()
        begin = planner.index("gradient_source::Selected backward_input_recipe(")
        method = planner[begin:planner.index("\nstruct DeferredProducer", begin)]
        begin = planner.index("enum class Kind {")
        kinds = planner[begin:planner.index(";", begin) + 1]
        source = r'''
#include "backward_stage.h"
#include <cassert>
''' + kinds + r'''
struct Stage {
  Kind kind=Kind::Conv;
  gradient_source::Selected gradient_inputs;
  std::vector<gradient_source::Finished> extras;
  std::optional<backward_mask::Plan> mask;
  backward_results::Plan results;
};
struct Submission {std::vector<int> stages;};
''' + method + r'''
int main() {
  // Permuted global IDs distinguish membership from a local/global index mixup.
  for (const auto& local : {std::vector<int>{0,2}, std::vector<int>{3,2}, std::vector<int>{3,0,2}})
    for (auto consumer : {Kind::Epi,Kind::BnB,Kind::Sum,Kind::Dx,Kind::Up})
      for (auto producer : {Kind::Epi,Kind::BnB,Kind::Sum,Kind::Dx,Kind::Up})
        for (bool declared : {false,true})
          for (int extra : {-1,0,3})
            for (bool synthetic : {false,true}) {
              std::vector<Stage> stages(4);
              stages[0].kind=stages[3].kind=producer;
              auto& s=stages[2];s.kind=consumer;
              s.gradient_inputs=gradient_source::identity({gradient_source::Read{14,0}},declared);
              s.extras={gradient_source::finished(17,1,extra)};
              s.mask=backward_mask::Plan{{19,1},backward_mask::Linear{}};
              s.results.publication=synthetic?backward_results::Publication{backward_results::NoNode{}}
                                             :backward_results::Publication{backward_results::EpilogueRows{}};
              const Submission sub{local};
              const bool local_extra=extra>=0 && std::find(local.begin(),local.end(),extra)!=local.end();
              // The primary is a finished tensor Read: an epilogue always zeroes it.
              const bool expected=declared || consumer==Kind::Epi;
              auto selected=backward_input_recipe(stages,sub,2);
              assert(std::get<gradient_source::Window>(selected).prologue==expected);
              // Finalizing one submission never mutates the original cache recipe.
              assert(std::get<gradient_source::Window>(s.gradient_inputs).prologue==declared);
              assert(std::get<gradient_source::Window>(backward_input_recipe(stages,{{2}},2)).prologue==expected);
              // The real generic projection applies the bit to both primary/extra.
              std::vector<BackwardStage> projected(local.size());
              size_t at=0;
              for (size_t i=0;i<local.size();++i) if(local[i]==2) at=i;
              projected[at].gradient_inputs=std::move(selected);
              auto found=std::find(local.begin(),local.end(),extra);
              const int local_source=found==local.end()?-1:int(found-local.begin());
              projected[at].extras={gradient_source::localize(s.extras[0],local_source)};
              const auto plan=plan_backward_inputs(projected,at);
              const auto& inputs=std::get<backward_inputs::Window>(plan.recipe);
              assert(inputs.size()==2 && plan.tensors.size()==(local_extra?1:2));
              for (const auto& input:inputs) assert(std::get<backward_inputs::Identity>(input).prologue==expected);
              if(local_extra) assert(std::get<backward_inputs::StageRows>(std::get<backward_inputs::Identity>(inputs[1]).source).stage==size_t(local_source));
            }
  std::vector<Stage> stages(3);stages[2].kind=Kind::Epi;
  stages[2].extras={gradient_source::finished(17,1,0)};
  // Stage rows only (no finished tensor), no extras: no prologue invented.
  stages[2].gradient_inputs=gradient_source::identity({gradient_source::StageRead{{0,0},false}});
  stages[2].extras.clear();
  assert(!std::get<gradient_source::Window>(backward_input_recipe(stages,{{0,2}},2)).prologue);
  // A finished-tensor extra (not stage rows) takes the prologue.
  stages[2].extras={gradient_source::finished(17,1)};
  assert(std::get<gradient_source::Window>(backward_input_recipe(stages,{{0,2}},2)).prologue);
  // Outside an epilogue stage the finished reads keep the declared bit.
  stages[2].kind=Kind::Sum;
  assert(!std::get<gradient_source::Window>(backward_input_recipe(stages,{{0,2}},2)).prologue);
  stages[2].kind=Kind::Epi;
  // Dense padding is independent of the identity padding shared with extras.
  stages[2].gradient_inputs=gradient_source::dense(0,false,gradient_source::dx_operands(23));
  stages[2].extras={gradient_source::finished(17,1,0)};
  const auto dense=std::get<gradient_source::Window>(backward_input_recipe(stages,{{0,2}},2));
  assert(dense.prologue && !std::get<gradient_source::Dense>(dense.inputs[0]).prologue);
  // Non-window prerequisites pass through without consuming an unrelated extra.
  stages[2].extras={gradient_source::finished(17,1,99)};
  stages[2].gradient_inputs=gradient_source::TransposedSplit{gradient_source::dx_operands(29)};
  const auto split=backward_input_recipe(stages,{{99,2}},2);
  assert(std::get<gradient_source::TransposedSplit>(split).operands.weight.reader==29);
  stages[2].gradient_inputs=gradient_source::Upsample{gradient_source::UpsampleSplit{gradient_source::Read{31,1}}};
  const auto up=backward_input_recipe(stages,{{99,2}},2);
  assert(std::get<gradient_source::Read>(std::get<gradient_source::Upsample>(up).input.source).reader==31);
  // Malformed declared-local references fail rather than use a different stage.
  stages[2].gradient_inputs=gradient_source::identity({gradient_source::Read{14,0}});
  bool rejected=false;
  try { backward_input_recipe(stages,{{99,2}},2); }
  catch(const std::out_of_range&) {rejected=true;}
  assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "policy.cpp", Path(folder) / "policy"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
