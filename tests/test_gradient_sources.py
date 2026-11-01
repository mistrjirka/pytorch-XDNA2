"""Finished gradient reads keep producer slices through submission lowering."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class GradientSourcesTest(unittest.TestCase):
    def test_finished_terms_keep_tensor_reads_and_localize_only_stage_slices(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "gradient_sources.h"
#include "stage_reads.h"
#include <cassert>
#include <array>
using namespace gradient_source;
int main() {
  {
    const std::vector<stage_reads::Rule> rules{stage_reads::Linked{0,0}, stage_reads::Argument{2}, stage_reads::Linked{1,1}};
    assert((stage_reads::external_arguments(rules, {-1,-1}) == std::vector<int>{0,2,1}));
    assert((stage_reads::external_arguments(rules, {0,-1}) == std::vector<int>{2,1}));
    assert((stage_reads::external_arguments(rules, {-1,0}) == std::vector<int>{0,2}));
    assert((stage_reads::external_arguments(rules, {0,1}) == std::vector<int>{2}));
    assert(stage_reads::external_arguments({}, {-1,-1}).empty());
    bool rejected = false;
    try { stage_reads::external_arguments({stage_reads::Argument{-1}}, {-1,-1}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { stage_reads::external_arguments({stage_reads::Linked{0,2}}, {-1,-1}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  {
    auto check_reads = [](const Selected& source, const std::vector<Finished>& extras,
                          const std::vector<std::pair<int,int>>& expected) {
      auto reads = external_reads(source, extras);
      assert(reads.size() == expected.size());
      for (size_t i = 0; i < reads.size(); ++i)
        assert(reads[i].reader == expected[i].first && reads[i].operand == expected[i].second);
    };
    check_reads(dense(0, false, dx_operands(7)), {finished(13, 1), finished(17, 0, 0)}, {{7,2},{13,1}});
    check_reads(identity({StageRead{{0,128},true}}), {finished(19,1)}, {{19,1}});
    check_reads(identity({Read{23,1}}), {}, {{23,1}});
    check_reads(identity({Merged{PoolDx{{29,0},{29,1},{29,7},3}}}), {finished(31,1)}, {{29,0},{29,7},{31,1}});
    check_reads(identity({Merged{PhaseDx{dx_operands(37),dx_operands(41),3}}}), {}, {{37,0},{37,2},{41,0},{41,2}});
    check_reads(identity({UpsampleSplit{Read{43,0}}}), {finished(47,1)}, {{43,0},{47,1}});
    check_reads(Upsample{UpsampleSplit{dx_operands(53,128)}}, {}, {{53,0},{53,2}});
    check_reads(TransposedSplit{dx_operands(59)}, {}, {{59,0},{59,2}});
    check_reads(Window{}, {}, {});
    assert(identity_only(Window{}) && identity_only(identity({Read{23,1}})));
    assert(identity_only(identity({StageRead{{0,128},true}})));
    assert(!identity_only(dense(0,false,dx_operands(7))));
    assert(!identity_only(identity({Merged{PoolDx{{29,0},{29,1},{29,7},3}}})));
    assert(!identity_only(identity({Merged{PhaseDx{dx_operands(37),dx_operands(41),3}}})));
    assert(!identity_only(identity({UpsampleSplit{Read{43,0}}})));
    assert(!identity_only(Upsample{UpsampleSplit{dx_operands(53)}}));
    assert(!identity_only(TransposedSplit{dx_operands(59)}));
    bool invalid_read = false;
    try { external_reads(identity({Read{}}), {}); }
    catch (const std::invalid_argument&) { invalid_read = true; }
    assert(invalid_read);
  }

  std::vector<Term> terms{{"stage", 19, 1}, {"dx", 7, 0}, {"dx", 11, 0}, {"outside", 4, 1}};
  assert(form_key(terms) == "dx+dx+outside+stage");
  assert(terms[0].kind == "stage" && terms[0].reader == 19 && terms[0].operand == 1);
  assert(terms[1].kind == "dx" && terms[1].reader == 7);
  assert(form_key({}).empty());
  auto external = finished(17, 1);
  assert(external.reader == 17 && external.operand == 1 && std::holds_alternative<Outside>(external.source));
  auto global = finished(19, 0, 0, 128);
  assert(std::get<StageRows>(global.source).stage == 0 && std::get<StageRows>(global.source).channel == 128);
  auto local = localize(global, 3);
  assert(local.reader == 19 && local.operand == 0);
  assert(std::get<StageRows>(local.source).stage == 3 && std::get<StageRows>(local.source).channel == 128);
  assert(std::get<StageRows>(global.source).stage == 0);
  auto other_submission = localize(global, -1);
  assert(other_submission.reader == 19 && other_submission.operand == 0);
  assert(std::holds_alternative<Outside>(other_submission.source));
  assert(std::holds_alternative<Outside>(localize(external, -1).source));
  Selected selected = dense(19, true, dx_operands(41, 256));
  std::get<Window>(selected).inputs.push_back(Identity{StageRead{{27, 128}, true}});
  auto mapped = localize(selected, [](int stage) { return stage == 19 ? 1 : stage == 27 ? 2 : -1; });
  const auto& inputs = std::get<Window>(mapped).inputs;
  assert(std::get<Dense>(inputs[0]).stage == 1 && std::get<Dense>(inputs[0]).prologue);
  const auto& operands = std::get<Dense>(inputs[0]).operands;
  assert(operands.gradient.reader == 41 && operands.gradient.operand == 0);
  assert(operands.input.reader == 41 && operands.input.operand == 1);
  assert(operands.weight.reader == 41 && operands.weight.operand == 2 && operands.channel == 256);
  const auto& read = std::get<StageRead>(std::get<Identity>(inputs[1]).source);
  assert(read.rows.stage == 2 && read.rows.channel == 128 && read.producer_width);
  assert(std::get<Dense>(std::get<Window>(selected).inputs[0]).stage == 19);
  bool missing = false;
  try { localize(selected, [](int) { return -1; }); }
  catch (const std::invalid_argument&) { missing = true; }
  assert(missing);
  auto untouched = localize(Selected{identity({Read{31, 1}})}, [](int) -> int { assert(false); return -1; });
  assert(std::get<Read>(std::get<Identity>(std::get<Window>(untouched).inputs[0]).source).reader == 31);
  auto pool_selected = Selected{identity({Merged{PoolDx{{51, 0}, {51, 1}, {51, 7}, 2}}}, true)};
  auto pool_local = localize(pool_selected, [](int) -> int { assert(false); return -1; });
  const auto& pool_input = std::get<Identity>(std::get<Window>(pool_local).inputs[0]);
  const auto& pool = std::get<PoolDx>(std::get<Merged>(pool_input.source).prerequisite);
  assert(pool.gradient.reader == 51 && pool.indices.operand == 7 && pool.kernel == 2);
  auto phases = Selected{identity({Merged{PhaseDx{dx_operands(61), dx_operands(67), 3}}}, true)};
  auto phase_local = localize(phases, [](int) -> int { assert(false); return -1; });
  const auto& phase_input = std::get<Identity>(std::get<Window>(phase_local).inputs[0]);
  const auto& phase = std::get<PhaseDx>(std::get<Merged>(phase_input.source).prerequisite);
  assert(phase.primary.weight.reader == 61 && phase.shortcut->gradient.reader == 67 && phase.kernel == 3);
  auto split = localize(Selected{TransposedSplit{dx_operands(71)}}, [](int) -> int { assert(false); return -1; });
  const auto& split_operands = std::get<TransposedSplit>(split).operands;
  assert(split_operands.gradient.reader == 71 && split_operands.input.operand == 1 && split_operands.weight.operand == 2);
  auto computed_up = localize(Selected{Upsample{UpsampleSplit{dx_operands(73, 128)}}},
                              [](int) -> int { assert(false); return -1; });
  const auto& up_operands = std::get<DxOperands>(std::get<Upsample>(computed_up).input.source);
  assert(up_operands.weight.reader == 73 && up_operands.channel == 128);
  auto finished_up = localize(Selected{identity({UpsampleSplit{Read{79, 0}}}, true)},
                              [](int) -> int { assert(false); return -1; });
  const auto& up_read = std::get<Read>(std::get<UpsampleSplit>(std::get<Identity>(std::get<Window>(finished_up).inputs[0]).source).source);
  assert(up_read.reader == 79 && up_read.operand == 0);
  for (auto values : {std::array<int, 4>{-1, 0, -1, 0}, {1, -1, -1, 0}, {1, 0, -2, 0},
                      {1, 0, 2, -1}, {1, 0, -1, 128}}) {
    bool invalid = false;
    try { finished(values[0], values[1], values[2], values[3]); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "gradient.cpp", Path(folder) / "gradient"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
