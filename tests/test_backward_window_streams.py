"""Declared internal inputs can lower complete non-epilogue windows early."""
import os
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from program_catalogue import catalogue


class BackwardWindowStreamsTest(unittest.TestCase):
    def test_actual_constructor_and_metadata_admission_without_buffers(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        def section(start, stop):
            at = native.index(start)
            return native[at:native.index(stop, at)]
        widths = section("  static bool narrow(", "  // Groups of a conv stream")
        geometry = section("  WindowStream conv(", "  // The sum stage of two")
        methods = section("  window_stream::MatrixRows describe_matrix_recipe(", "  void lower_window(")
        unary = section("  bool unary_backward(size_t k)", "\n\n")
        copy = section("  bool copy_gradient(size_t k)", "  void declare_window_output(")
        recipe_type = section("  using MatrixRecipe =", "  std::vector<std::optional<MatrixRecipe>>")
        handoffs = section("  const row_declarations::Declaration* declared_rows(", "  std::optional<SavedInputProjection> project_ready_boundary(")
        handoffs += "  void plan_row_handoffs(const row_declarations::Table& values) {\n"
        handoffs += section("    for (size_t k = 0; k < n_st; ++k) {\n      if (!stage_handlers[k]->epilogue", "    declare_program_schedule();")
        handoffs += "  }\n"
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
using WindowStream=window_stream::Descriptor;
#include "backward_stage.h"
#include "window_inputs.h"
#include "row_declarations.h"
#include "row_input_projection.h"
#include "canonical_raster.h"
#include <algorithm>
#include <cassert>
#include <string>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("undeclared mask");}while(false)

struct Grid {
  int64_t B=1,H=16,W=16,groups=2,wp=18,m_total=324,read_rows=512;
''' + widths + r'''
  int64_t conv_groups(int64_t c)const{return narrow(c)?4:groups;}
  window_inputs::OutputBuffer output_plan(int64_t,int64_t)const {throw std::runtime_error("unexpected projected output in whole-read fixture");}
''' + geometry + r'''
};
struct Entry {std::string key,arguments;WindowStream descriptor;};
using StreamList=std::vector<Entry>;
void add_stream(std::vector<Entry>& entries,const WindowStream& s){entries.push_back({s.key(),s.args(),s});}
struct Exec;
struct Handler {bool epilogue=false;window_stream::MatrixRows(Exec::*describe_matrix_recipe)(size_t)=nullptr;};
struct Exec {
  size_t n_st=1;Grid g;
  std::vector<BackwardStage> S{1};
  std::vector<int64_t> cw{128},cdy{256};
  std::vector<const Handler*> stage_handlers{1};
  std::vector<bool> internal_inputs_declared{true};
''' + recipe_type + r'''
  std::vector<std::optional<MatrixRecipe>> matrix_recipes{1};
  auto needs(size_t k)const{return std::visit([](const auto& r){return r.needs;},matrix_recipes.at(k).value());}
  std::vector<window_inputs::Inputs> inputs{1};
  std::vector<std::vector<Entry>> geometry_streams{1};
  struct EpilogueWindow {window_inputs::EpilogueLayout layout;Entry descriptor;};
  std::vector<std::optional<EpilogueWindow>> epilogue_windows{1};
  std::shared_ptr<const step_graph::Dataflow> provenance;
  // The buffer-less fixture cannot run the real state-rows declaration (no
  // order/nodes); the spliced canonical loop stores into this stub member.
  struct CanonicalRowsSource {
    gradient_source::Read argument;step_graph::Read read;row_copy::Plan copy;
    std::shared_ptr<void> rows;std::optional<int> tensor,stamp;size_t stream_index=0;
  };
  std::vector<std::vector<CanonicalRowsSource>> canonical_rows_sources{1};
  void declare_state_rows_reads() {}
  void declare_program_schedule() {}
''' + unary + copy + methods + handoffs + r'''
};
int main(){
  auto& catalogue=program_stream::catalogue();
SETUP
  catalogue.validate();
  Handler window{false,&Exec::describe_matrix_recipe},epilogue{true,&Exec::describe_matrix_recipe},other;
  using namespace window_inputs;
  for(int64_t width:{64,128,256})for(bool dense_prologue:{false,true})for(bool identity:{false,true}){
    Exec e;e.stage_handlers[0]=&window;e.cw[0]=width;
    e.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Dense{0,dense_prologue,gradient_source::dx_operands(17)}};
    if(identity)std::get<backward_inputs::Window>(e.S[0].input_plan.recipe).push_back(
      backward_inputs::Identity{backward_inputs::StageRows{1,0},true,0});
    e.inputs[0]={{StageRows{0,0,false},2,128,Weights::Dense,dense_prologue}};
    if(identity)e.inputs[0].push_back({StageRows{1,0,true},2,128,Weights::Identity,true});
    e.declare_internal_window_streams();assert(e.geometry_streams[0].size()==1);
    const auto& early=e.geometry_streams[0][0];const auto late=e.describe_window(0,0,0);
    assert(early.key==late.key() && early.arguments==late.args());
    const auto& s=early.descriptor;
    assert(s.narrow==(width==64) && s.epilogue==0 && s.epi_dot==0 && s.chunks==(identity?4:2));
    assert(s.prologue==int(dense_prologue)+(identity?2:0));
    if(identity){assert(s.in_cin==0 && s.srcs.size()==2);assert(s.classes==std::vector<int64_t>({2,2,0,0,0}));}
    else assert(s.in_cin==128 && s.srcs.empty() && s.classes.empty());
    // Unknown tensor layout must stay late even though the constructor is shared.
    e.geometry_streams[0].clear();e.internal_inputs_declared[0]=false;
    e.declare_internal_window_streams();assert(e.geometry_streams[0].empty() && e.matrix_recipes[0]);
    assert(e.needs(0).capabilities.count("window/engine/conv"));
    e.internal_inputs_declared[0]=true;e.stage_handlers[0]=&epilogue;
    e.declare_internal_window_streams();assert(e.geometry_streams[0].empty());
    const auto masked=e.describe_window(0,256,128);assert(masked.epilogue==256 && masked.epi_dot==128);
    bool rejected=false;try{e.describe_window(0,0,0);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
    e.stage_handlers[0]=&other;e.declare_internal_window_streams();assert(e.geometry_streams[0].empty());
  }
  // Three distinct values and two independent saved strides select a copy
  // producer, never an identity matrix that changes the gradient's bits.
  for(int64_t width:{64,128,256}) {
    Exec saved;saved.cw[0]=width;saved.stage_handlers[0]=&epilogue;
    saved.S[0].mask=backward_mask::Plan{{7,1},backward_mask::LogSigmoid{{7,2}}};
    saved.S[0].input_plan.recipe=backward_inputs::Window{
      backward_inputs::Identity{backward_inputs::Tensor{0},true,0}};
    saved.inputs[0]={{TensorRows{0},Grid::bw(width)/64,Grid::bw(width),Weights::Identity,true}};
    assert(saved.S[0].mask->read().operand==1 && saved.S[0].mask->buffer_read()->operand==2);
    saved.declare_matrix_recipes();
    assert(saved.copy_gradient(0));
    assert(saved.needs(0).capabilities==std::set<std::string>({
      "window/engine/materialize","window/fragment/log_sigmoid_backward"}));
    const auto stream=saved.describe_window(0,64,0,128);
    assert(stream.mat && !stream.narrow && stream.groups==2 && stream.saved==64 && stream.saved_buffer==128);
    assert(stream.exports==1 && stream.log_sigmoid_backward && !stream.prologue);
    bool no_buffer=false;try{saved.describe_window(0,64,0);}catch(const std::runtime_error&){no_buffer=true;}assert(no_buffer);
    // A real dense gradient keeps the convolution producer and both reads.
    saved.S[0].input_plan.recipe=backward_inputs::Window{
      backward_inputs::Dense{0,false,gradient_source::dx_operands(17)}};
    saved.inputs[0]={{StageRows{0,0,false},2,128,Weights::Dense,false}};
    saved.declare_matrix_recipes();assert(!saved.copy_gradient(0));
    const auto dense=saved.describe_window(0,128,0,256);
    assert(!dense.mat && dense.log_sigmoid_backward && dense.saved==128 && dense.saved_buffer==256);
  }
  Exec transposed;transposed.stage_handlers[0]=&window;
  transposed.S[0].input_plan.recipe=backward_inputs::TransposedSplit{gradient_source::dx_operands(17)};
  transposed.declare_internal_window_streams();
  const auto& split=transposed.geometry_streams[0].at(0).descriptor;
  assert(split.chunks==8 && split.in_cin==512 && split.prologue==30 && split.kernel==4);
  assert(split.classes==std::vector<int64_t>({0,2,2,2,2}));
  transposed.g.wp=38;transposed.cw[0]=transposed.cdy[0]=64;
  const auto retained=transposed.describe_window(0,0,0);
  assert(retained.key()==split.key() && retained.args()==split.args());
  // Features exist with neither input rows nor a mask stride. The actual
  // descriptor must still await a real width and agree with that declaration.
  Exec unknown;unknown.stage_handlers[0]=&epilogue;unknown.internal_inputs_declared[0]=false;
  unknown.S[0].input_plan.recipe=backward_inputs::Window{
    backward_inputs::Identity{backward_inputs::Tensor{0},true,0}};
  unknown.S[0].input_plan.tensors={{0,0}};
  unknown.declare_internal_window_streams();assert(unknown.geometry_streams[0].empty() && unknown.inputs[0].empty());
  assert(unknown.matrix_recipes[0] && unknown.needs(0).capabilities==std::set<std::string>({
    "window/engine/conv","window/fragment/prologue","window/fragment/epilogue"}));
  bool no_width=false;try{unknown.describe_window(0,0,0);}catch(const std::runtime_error&){no_width=true;}assert(no_width);
  unknown.inputs[0]={{TensorRows{0},2,512,Weights::Identity,true}};
  for(int64_t mask_width:{128,256,512}) {
    auto descriptor=unknown.describe_window(0,mask_width,0);assert(descriptor.epilogue==mask_width);
    const auto actual=program_stream::catalogue().select("conv3x3w",descriptor.selectors());
    assert(actual.needs.capabilities==unknown.needs(0).capabilities);
  }
  unknown.inputs[0][0].prologue=false;
  bool mismatch=false;try{unknown.describe_window(0,128,0);}catch(const std::runtime_error&){mismatch=true;}assert(mismatch);
  unknown.S[0].input_plan.recipe=backward_inputs::Window{};
  bool missing=false;try{unknown.declare_matrix_recipes();}catch(const std::invalid_argument&){missing=true;}assert(missing);
  unknown.stage_handlers[0]=&other;unknown.declare_matrix_recipes();assert(!unknown.matrix_recipes[0]);
  bool missing_recipe=false;try{unknown.describe_window(0,128,0);}catch(const std::bad_optional_access&){missing_recipe=true;}assert(missing_recipe);
  const auto feature=program_stream::window_features(program_stream::WindowSelectors{});
  const window_stream::MatrixRows matrix{1,18,false,feature};
  bool bad_chunks=false;try{window_stream::describe(matrix,window_stream::MatrixOperands{
    2,window_stream::SourceRows{{{1,128}}},std::nullopt,0,0});}catch(const std::runtime_error&){bad_chunks=true;}assert(bad_chunks);
  bool bad_classes=false;try{window_stream::describe(matrix,window_stream::MatrixOperands{
    2,window_stream::DirectRows{128},std::array<int64_t,5>{3,0,0,0,0},0,0});}catch(const std::runtime_error&){bad_classes=true;}assert(bad_classes);
  bool missing_sources=false;try{window_stream::SourceRows empty({});}catch(const std::runtime_error&){missing_sources=true;}assert(missing_sources);
  // The actual handoff consumes only declared views/writers, with no tensors or BOs.
  Exec e;e.stage_handlers[0]=&epilogue;
  e.inputs[0]={{StageRows{0,0,true},2,128,Weights::Identity,false}};
  e.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Identity{backward_inputs::StageRows{0,0},false,0}};
  e.declare_matrix_recipes();
  e.S[0].mask=backward_mask::Plan{{1,1},backward_mask::Linear{}};
  step_graph::Tensor view;view.sid=7;view.dtype="BFloat16";view.xdna=true;
  view.sizes={1,128,16,16};view.strides={32768,256,16,1};
  step_graph::Dataflow flow;flow.writes.resize(2);flow.reads.resize(2);
  flow.writes[0].push_back({view,step_graph::Output{0}});flow.reads[1].push_back({view,{1,{}},0});
  e.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  const auto rows=window_inputs::output_rows(18,324,128,51200,204800);assert(rows);
  row_declarations::Table table;table.declare({0,0},{view,{0,*rows,1,forward_row_values::Identity{}}});
  e.plan_row_handoffs(table);assert(e.epilogue_windows[0] && e.epilogue_windows[0]->layout.matches(128,0));
  assert(e.epilogue_windows[0]->descriptor.key==e.describe_window(0,128,0).key());
  assert(!e.epilogue_windows[0]->layout.matches(64,0)); // A changed actual format takes the late constructor.
  e.S[0].consumer=0;e.S[0].node=1;e.epilogue_windows[0].reset();
  e.plan_row_handoffs(table);assert(e.epilogue_windows[0] && e.epilogue_windows[0]->layout.matches(128,0));
  auto buffer_view=view;buffer_view.sid=8;
  flow.writes[0].push_back({buffer_view,step_graph::Output{1}});
  flow.reads[1][0].view=buffer_view;
  table.declare({0,1},{buffer_view,{0,*rows,1,forward_row_values::Identity{},1}});
  e.provenance=std::make_shared<const step_graph::Dataflow>(flow);e.epilogue_windows[0].reset();
  e.plan_row_handoffs(table);assert(e.epilogue_windows[0] && e.epilogue_windows[0]->layout.matches(128,0));
  flow.reads.resize(3);flow.reads[2].push_back({view,{1,{}},0});
  e.S.emplace_back();e.S[1].node=2;e.S[0].consumer=1;
  e.provenance=std::make_shared<const step_graph::Dataflow>(flow);e.epilogue_windows[0].reset();
  e.plan_row_handoffs(table);assert(e.epilogue_windows[0] && e.epilogue_windows[0]->layout.matches(128,128));
  flow.reads[1][0].producer.reset();e.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  e.epilogue_windows[0].reset();e.plan_row_handoffs(table);assert(!e.epilogue_windows[0]);
}
'''.replace('SETUP', catalogue_setup(catalogue(), 'catalogue'))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "windows.cpp", Path(folder) / "windows"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
