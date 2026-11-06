"""Selected backward inputs retain read identities and prerequisite roles."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class BackwardStageTest(unittest.TestCase):
    def test_input_recipes_without_runtime_rows(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "backward_stage.h"
#include <cassert>
using namespace backward_inputs;
using B = BackwardStage;
int main() {
  {
    using namespace backward_results;
    Recipe recipe{EpilogueRows{}, {{31, LazyResult::Add}}, {{41, LazyResult::ConvDx}, {47, LazyResult::Op}}};
    const auto results = compose(recipe, {gradient_source::finished(37, 0), gradient_source::finished(31, 1)}, {39});
    assert(std::holds_alternative<EpilogueRows>(results.publication));
    assert(results.deferred.size() == 6);
    const int nodes[] = {31,37,31,39,41,47};
    for (size_t i = 0; i < 6; ++i) assert(results.deferred[i].node == nodes[i]);
    assert(results.deferred[2].kind == LazyResult::Add && results.deferred[4].kind == LazyResult::ConvDx);
    assert(results.deferred[5].kind == LazyResult::Op);
    const auto synthetic = compose(Recipe{}, {}, {});
    assert(std::holds_alternative<NoNode>(synthetic.publication) && synthetic.deferred.empty());
    assert(before_node(61, results) == 31 && before_node(19, results) == 19);
    assert(before_node(23, synthetic) == 23);
    bool invalid_deadline = false;
    try { before_node(-1, synthetic); } catch (const std::invalid_argument&) { invalid_deadline = true; }
    assert(invalid_deadline);
    bool rejected = false;
    try { compose(Recipe{Rows{}, {}, {{-1, LazyResult::ConvDx}}}, {}, {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { compose(Recipe{}, {}, {-1}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { compose(Recipe{Rows{}, {{-1, LazyResult::Add}}, {}}, {}, {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  backward_mask::Plan relu{{17, 1}, backward_mask::Relu{}};
  backward_mask::Plan leaky{{19, 1}, backward_mask::Leaky{0.2f}};
  backward_mask::Plan linear{{23, 1}, backward_mask::Linear{}};
  assert(relu.relu() && relu.slope() == 0.f && relu.read().reader == 17);
  assert(!leaky.relu() && leaky.slope() == 0.2f && leaky.read().operand == 1);
  assert(!linear.relu() && linear.slope() == 1.f && linear.read().reader == 23);
  backward_mask::Plan negative{{19, 1}, backward_mask::Leaky{-0.2f}};
  assert(negative.slope() == -0.2f);
  bool invalid_mask = false;
  try { backward_mask::Plan{}.read(); }
  catch (const std::invalid_argument&) { invalid_mask = true; }
  assert(invalid_mask);

  std::vector<B> stages(3);
  auto& stage = stages[2];
  // Inputs retain their own producer, weight read and channel slice.
  stage.gradient_inputs = gradient_source::dense(0, true, gradient_source::dx_operands(7, 128));
  stage.extras = {gradient_source::finished(8, 1, 1, 128)};
  auto planned = plan_backward_inputs(stages, 2);
  auto& inputs = std::get<Window>(planned.recipe);
  assert(inputs.size() == 2 && planned.tensors.empty());
  assert(std::get<Dense>(inputs[0]).stage == 0 && std::get<Dense>(inputs[0]).prologue);
  const auto* dense = planned.dense();
  assert(dense && dense->operands.gradient.reader == 7 && dense->operands.gradient.operand == 0);
  assert(dense->operands.input.operand == 1 && dense->operands.weight.operand == 2 && dense->operands.channel == 128);
  const auto& extra = std::get<Identity>(inputs[1]);
  assert(std::get<StageRows>(extra.source).stage == 1 && std::get<StageRows>(extra.source).channel == 128);
  assert(extra.width_stage == 1 && !extra.prologue);

  auto selected = gradient_source::dense(0, false, gradient_source::dx_operands(7));
  selected.inputs.push_back(gradient_source::Identity{gradient_source::StageRead{{1, 0}, false}});
  stage.gradient_inputs = selected;
  stage.extras.clear();
  planned = plan_backward_inputs(stages, 2);
  assert(!std::get<Dense>(std::get<Window>(planned.recipe)[0]).prologue);
  const auto& skip = std::get<Identity>(std::get<Window>(planned.recipe)[1]);
  assert(std::get<StageRows>(skip.source).stage == 1 && skip.width_stage == 2);

  stage.gradient_inputs = gradient_source::identity({gradient_source::Read{14, 1}});
  stage.extras = {gradient_source::finished(15, 0), gradient_source::finished(16, 1)};
  planned = plan_backward_inputs(stages, 2);
  assert(planned.gradient == 0 && planned.tensors.size() == 3);
  assert(planned.tensors[0].reader == 14 && planned.tensors[0].operand == 1);
  assert(planned.tensors[1].reader == 15 && planned.tensors[2].operand == 1);
  assert(std::get<Tensor>(std::get<Identity>(std::get<Window>(planned.recipe)[2]).source).value == 2);

  stage.extras.clear();
  stage.gradient_inputs = gradient_source::identity(
      {gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), {}, 3}}}, true);
  planned = plan_backward_inputs(stages, 2);
  assert(planned.tensors.empty() && !planned.gradient);
  assert(std::holds_alternative<Merged>(std::get<Identity>(std::get<Window>(planned.recipe)[0]).source));
  assert(std::get<Identity>(std::get<Window>(planned.recipe)[0]).prologue);
  assert(planned.phase() && planned.phase()->primary.weight.reader == 31 && planned.phase()->kernel == 3);
  assert(!planned.phase()->shortcut && !planned.pool());
  stage.gradient_inputs = gradient_source::identity(
      {gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), gradient_source::dx_operands(37), 3}}}, true);
  planned = plan_backward_inputs(stages, 2);
  assert(planned.phase()->shortcut && planned.phase()->shortcut->gradient.reader == 37);
  stage.gradient_inputs = gradient_source::identity(
      {gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), {}, 4}}}, true);
  assert(plan_backward_inputs(stages, 2).phase()->kernel == 4);
  stage.gradient_inputs = gradient_source::identity(
      {gradient_source::Merged{gradient_source::PoolDx{{31, 0}, {31, 1}, {31, 7}, 3}}}, true);
  planned = plan_backward_inputs(stages, 2);
  const auto* pool = planned.pool();
  assert(pool && pool->gradient.reader == 31 && pool->gradient.operand == 0);
  assert(pool->input.operand == 1 && pool->indices.operand == 7 && pool->kernel == 3);
  assert(!planned.dense() && planned.tensors.empty());
  assert(std::get<Identity>(std::get<Window>(planned.recipe)[0]).prologue);
  stage.gradient_inputs = gradient_source::identity(
      {gradient_source::UpsampleSplit{gradient_source::dx_operands(41, 256)}}, true);
  planned = plan_backward_inputs(stages, 2);
  assert(std::holds_alternative<UpsampleSplit>(std::get<Identity>(std::get<Window>(planned.recipe)[0]).source));
  assert(planned.upsample_dx()->weight.reader == 41 && planned.upsample_dx()->channel == 256);
  assert(!planned.upsample_stage());
  stage.gradient_inputs = gradient_source::identity({gradient_source::UpsampleSplit{gradient_source::Read{47, 1}}}, true);
  planned = plan_backward_inputs(stages, 2);
  assert(planned.upsample() && !planned.upsample_dx());
  assert(std::get<gradient_source::Read>(planned.upsample()->source).reader == 47);
  assert(std::get<gradient_source::Read>(planned.upsample()->source).operand == 1);
  stage.gradient_inputs = gradient_source::Upsample{gradient_source::UpsampleSplit{gradient_source::dx_operands(41, 256)}};
  planned = plan_backward_inputs(stages, 2);
  assert(planned.upsample_stage() && planned.upsample_dx()->channel == 256 && !planned.dense());
  stage.gradient_inputs = gradient_source::Upsample{gradient_source::UpsampleSplit{gradient_source::Read{47, 1}}};
  planned = plan_backward_inputs(stages, 2);
  assert(planned.upsample_stage() && !planned.upsample_dx() && planned.tensors.empty());
  stage.gradient_inputs = gradient_source::identity({gradient_source::StageRead{{0, 128}, true}}, true);
  planned = plan_backward_inputs(stages, 2);
  const auto& slice = std::get<Identity>(std::get<Window>(planned.recipe)[0]);
  assert(slice.width_stage == 0 && std::get<StageRows>(slice.source).channel == 128);
  stage.gradient_inputs = gradient_source::TransposedSplit{gradient_source::dx_operands(43)};
  planned = plan_backward_inputs(stages, 2);
  assert(std::holds_alternative<TransposedSplit>(planned.recipe));
  assert(planned.transposed()->operands.gradient.reader == 43 && planned.transposed()->operands.weight.operand == 2);
  assert(!planned.dense() && !planned.pool() && !planned.phase());
  stage.gradient_inputs = gradient_source::Window{};
  assert(std::get<Window>(plan_backward_inputs(stages, 2).recipe).empty());
  stage.extras = {gradient_source::finished(25, 1)};
  planned = plan_backward_inputs(stages, 2);
  assert(!planned.gradient && planned.tensors.size() == 1 && planned.tensors[0].reader == 25);

  // Every primary/extra identity consumes the declared prologue instruction.
  // The generic projection has no producer-role or mask-based padding policy.
  stage.gradient_inputs = gradient_source::identity({gradient_source::Read{14, 0}}, true);
  stage.extras = {gradient_source::finished(25, 1, 0)};
  planned = plan_backward_inputs(stages, 2);
  for (const auto& input : std::get<Window>(planned.recipe)) assert(std::get<Identity>(input).prologue);
  stage.gradient_inputs = gradient_source::identity({gradient_source::Read{14, 0}}, false);
  stage.mask = relu;
  stage.results.publication = backward_results::EpilogueRows{};
  planned = plan_backward_inputs(stages, 2);
  for (const auto& input : std::get<Window>(planned.recipe)) assert(!std::get<Identity>(input).prologue);
  // No stage: the dX of a finished gradient, read as the conv's dY tensor.
  stage.gradient_inputs = gradient_source::dense(-1, false, gradient_source::dx_operands(7));
  stage.extras.clear();
  planned = plan_backward_inputs(stages, 2);
  assert(planned.dense() && planned.dense()->tensor && planned.gradient == planned.dense()->tensor->value &&
         planned.tensors.at(*planned.gradient).reader == 7 && planned.tensors.at(*planned.gradient).operand == 0);
  // It is the primary tensor read: a second one is ambiguous.
  auto outside_twice = gradient_source::dense(-1, false, gradient_source::dx_operands(7));
  outside_twice.inputs.push_back(gradient_source::Identity{gradient_source::Read{14, 0}});
  stage.gradient_inputs = outside_twice;
  {
    bool rejected = false;
    try { plan_backward_inputs(stages, 2); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  for (const auto& invalid : {gradient_source::Selected{gradient_source::identity({gradient_source::StageRead{{3, 0}, true}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Read{-1, 0}})},
                              gradient_source::Selected{gradient_source::dense(0, false, gradient_source::dx_operands(-1))},
                              gradient_source::Selected{gradient_source::dense(0, false, gradient_source::dx_operands(7, 1))},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Merged{gradient_source::PoolDx{{-1, 0}, {31, 1}, {31, 7}, 3}}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Merged{gradient_source::PoolDx{{31, 0}, {31, 1}, {31, 7}, 5}}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Merged{}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), {}, 1}}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), gradient_source::dx_operands(37), 4}}})},
                              gradient_source::Selected{gradient_source::TransposedSplit{}},
                              gradient_source::Selected{gradient_source::TransposedSplit{gradient_source::dx_operands(43, 128)}},
                              gradient_source::Selected{gradient_source::Upsample{}},
                              gradient_source::Selected{gradient_source::identity({gradient_source::UpsampleSplit{gradient_source::Read{-1, 0}}})},
                              gradient_source::Selected{gradient_source::identity({gradient_source::UpsampleSplit{gradient_source::dx_operands(41, 1)}})}}) {
    stage.gradient_inputs = invalid;
    bool rejected = false;
    try { plan_backward_inputs(stages, 2); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  auto multiple = gradient_source::dense(0, false, gradient_source::dx_operands(7));
  multiple.inputs.push_back(gradient_source::Dense{1, false, gradient_source::dx_operands(8)});
  stage.gradient_inputs = multiple;
  bool rejected = false;
  try { plan_backward_inputs(stages, 2); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  auto duplicate_merge = gradient_source::identity(
      {gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31), {}, 3}}}, true);
  duplicate_merge.inputs.push_back(gradient_source::Identity{
      gradient_source::Merged{gradient_source::PoolDx{{37, 0}, {37, 1}, {37, 7}, 2}}});
  stage.gradient_inputs = duplicate_merge;
  rejected = false;
  try { plan_backward_inputs(stages, 2); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  auto duplicate_up = gradient_source::identity({gradient_source::UpsampleSplit{gradient_source::Read{47, 0}}}, true);
  duplicate_up.inputs.push_back(gradient_source::Identity{gradient_source::UpsampleSplit{gradient_source::dx_operands(41)}});
  stage.gradient_inputs = duplicate_up;
  rejected = false;
  try { plan_backward_inputs(stages, 2); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}

'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "inputs.cpp", Path(folder) / "inputs"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
