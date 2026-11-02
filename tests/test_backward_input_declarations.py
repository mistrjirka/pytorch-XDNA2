"""Internal backward inputs declare stable row slots before data preparation."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class BackwardInputDeclarationsTest(unittest.TestCase):
    def test_actual_projection_with_unallocated_producers_and_late_tensor_rows(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        start = native.index("  static int64_t rows_rs(")
        methods = native[start:native.index("  std::optional<Rows> source_rows(", start)]
        start = native.index("  static bool narrow(")
        widths = native[start:native.index("  // Groups of a conv stream", start)]
        source = r'''
#include "backward_stage.h"
#include "window_inputs.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("tensor rows not prepared");}while(false)
struct XdnaConvRows {int64_t row_stride=0;};
struct Conv3x3wPacked {int value=0;};
struct Grid {
''' + widths + r'''
};
std::atomic<uint64_t> g_declared_backward_inputs{0};
struct Exec {
  struct BufferValue {window_inputs::ValueSlot<Conv3x3wPacked> slot;std::optional<int64_t> block_channels;};
  size_t n_st=3;
  std::vector<BackwardStage> S{3};
  std::vector<int64_t> cw{128,256,256},cdy{0,0,256};
  std::vector<window_inputs::Inputs> inputs{3};
  std::vector<bool> internal_inputs_declared=std::vector<bool>(3,false);
  std::vector<std::optional<window_inputs::Source>> prerequisite_input{3};
  std::vector<std::vector<std::shared_ptr<XdnaConvRows>>> tensor_rows{3};
  std::vector<window_inputs::ValueSlot<XdnaConvRows>> tensor_values;
  std::vector<BufferValue> buffer_values;
  std::vector<std::shared_ptr<Conv3x3wPacked>> merged{3},up_rows{3},dxt_rows{3};
''' + methods + r'''
};
int main(){
  using namespace backward_inputs;
  Exec e;
  e.S[0].input_plan.recipe=TransposedSplit{gradient_source::dx_operands(29)};
  e.S[1].input_plan.recipe=Window{Identity{Tensor{0},true,1}};e.tensor_rows[1].resize(1);
  e.S[2].input_plan.recipe=Window{
    Dense{1,true,gradient_source::dx_operands(7)},Identity{StageRows{0,128},false,0},
    Identity{Merged{gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(31),{},3}}},true,2},
    Identity{UpsampleSplit{gradient_source::UpsampleSplit{gradient_source::Read{41,1}}},true,2}};
  e.declare_internal_window_inputs();
  assert(e.internal_inputs_declared[0] && !e.internal_inputs_declared[1] && e.internal_inputs_declared[2]);
  assert(e.inputs[1].empty() && e.inputs[2].size()==5 && e.tensor_values.empty());
  assert(e.buffer_values.size()==3 && !e.merged[2] && !e.up_rows[2] && !e.dxt_rows[0]);
  const auto& in=e.inputs[2];
  for(size_t i=0;i<2;++i){
    const auto& rows=std::get<window_inputs::StageRows>(in[i].source);
    assert(rows.stage==1 && rows.block==int64_t(i) && !rows.follows_output_block);
    assert(in[i].chunks==2 && in[i].row_stride==128 && in[i].weights==window_inputs::Weights::Dense && in[i].prologue);
  }
  const auto& rows=std::get<window_inputs::StageRows>(in[2].source);
  assert(rows.stage==0 && rows.block==1 && rows.follows_output_block && !in[2].prologue);
  assert(in[3].row_stride==128 && in[3].chunks==2 && in[4].row_stride==512 && in[4].chunks==8);
  const auto merged_id=std::get<window_inputs::BufferRows>(in[3].source).value;
  const auto up_id=std::get<window_inputs::BufferRows>(in[4].source).value;
  const auto split_id=std::get<window_inputs::BufferRows>(*e.prerequisite_input[0]).value;
  assert(e.buffer_values[merged_id].block_channels==256 && !e.buffer_values[up_id].block_channels);
  assert(&e.buffer_values[merged_id].slot.get()==&e.merged[2]);
  assert(&e.buffer_values[up_id].slot.get()==&e.up_rows[2]);
  assert(&e.buffer_values[split_id].slot.get()==&e.dxt_rows[0]);
  e.merged[2]=std::make_shared<Conv3x3wPacked>();e.merged[2]->value=19;
  e.up_rows[2]=std::make_shared<Conv3x3wPacked>();e.dxt_rows[0]=std::make_shared<Conv3x3wPacked>();
  assert(window_inputs::bound_value(e.buffer_values[merged_id].slot)->value==19);
  e.tensor_rows[1][0]=std::make_shared<XdnaConvRows>();e.tensor_rows[1][0]->row_stride=512;
  e.lower_inputs();
  assert(g_declared_backward_inputs==2 && e.inputs[2].size()==5 && e.buffer_values.size()==3);
  assert(e.inputs[1].size()==1 && e.inputs[1][0].row_stride==512 && e.inputs[1][0].chunks==2);
  const auto tensor_id=std::get<window_inputs::TensorRows>(e.inputs[1][0].source).value;
  assert(&e.tensor_values[tensor_id].get()==&e.tensor_rows[1][0]);
  std::weak_ptr<Conv3x3wPacked> old=e.merged[2];
  e.merged[2]=std::make_shared<Conv3x3wPacked>();e.merged[2]->value=23;
  assert(old.expired() && window_inputs::bound_value(e.buffer_values[merged_id].slot)->value==23);
  e.merged[2].reset();bool rejected=false;
  try{window_inputs::bound_value(e.buffer_values[merged_id].slot);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  // One external tensor keeps the entire stage late, including a dense prefix.
  Exec late;late.S[2].input_plan.recipe=Window{Dense{0,false,gradient_source::dx_operands(7)},Identity{Tensor{0},false,2}};
  late.tensor_rows[2].resize(1);late.declare_internal_window_inputs();assert(late.inputs[2].empty() && !late.internal_inputs_declared[2]);
  rejected=false;try{late.lower_inputs();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  // A standalone upsample keeps its own controller, not fabricated row inputs.
  Exec up;up.S[2].input_plan.recipe=Upsample{gradient_source::UpsampleSplit{gradient_source::Read{41,1}}};
  up.declare_internal_window_inputs();assert(up.internal_inputs_declared[2] && up.inputs[2].empty() && up.buffer_values.empty());
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "declarations.cpp", Path(folder) / "declarations"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
