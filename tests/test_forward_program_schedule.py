"""Forward metadata must predict every emitted kernel before source preparation."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


class ForwardProgramScheduleTest(unittest.TestCase):
    def test_actual_declaration_order_without_sources(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        at = native.index("  void schedule_stream(")
        methods = (native[at:native.index('  bool bias_parameter_supported(size_t k)', at)] +
                   native[native.index('  void declare_forward_schedule()', at):native.index('  void lower_conv(size_t k)', at)])
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
#include "coefficient_layout.h"
#include "forward_row_values.h"
#include "step_schedule.h"
#include <cassert>
#include <variant>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("missing handler");}while(false)
using StreamList=program_stream::StreamList;
using WindowStream=window_stream::Descriptor;
using Normal=program_stream::Required<window_stream::Normal>;
void add_stream(StreamList& list,const WindowStream& s){list.push_back({"conv3x3w",s.key(),s.args(),s.selectors()});}
struct Grid {static int64_t blocks(int64_t c){return (c+127)/128;}};
struct Geometry {int64_t channels,up;};
struct Exec;
struct Handler {void(Exec::*declare_program_stages)(size_t)=nullptr;};
struct Stage {const Handler* handler=nullptr;std::optional<int> parts;};
struct Base {virtual ~Base()=default;virtual step_schedule::Kernels declared_kernels()const{return {};}
  step_schedule::Kernels parameter_field_prefixes;
  auto parameter_field_kernels()const{return parameter_field_prefixes;}
};
struct Exec : Base {
  struct SplitRows {program_stream::Required<window_stream::Split> split;int64_t blocks;size_t producer;};
  struct TapRecipe {program_partition::Requirement needs;int64_t blocks;};
  struct CoefficientWindow {coefficient_layout::Plan layout;WindowStream descriptor;};
  struct CoefTarget {int stage=-1;};
  struct ProjectionTile {program_stream::Required<window_stream::Materialize> work;};
  struct InputProjection {std::vector<ProjectionTile> tiles;};
  std::vector<std::array<std::optional<InputProjection>,2>> input_projections{1};
  struct StateRowsRequest {program_partition::Requirement needs;};
  struct StateRowsSource {StateRowsRequest declaration;};
  std::vector<std::array<std::optional<StateRowsSource>,2>> field_rows_sources{1};
  std::vector<std::array<std::optional<StateRowsSource>,2>> raw_rows_sources{1};
  size_t n_st=1;
  std::vector<Stage> S{1};
  std::vector<int64_t> cin{128},cout{128};
  std::vector<bool> tc{false},s2{false},mx{false};
  std::vector<std::vector<CoefTarget>> coef{1};
  std::vector<std::optional<SplitRows>> splits{1};
  std::vector<std::optional<std::vector<Geometry>>> declared_parts{1};
  std::vector<std::array<std::optional<forward_row_values::Source>,2>> source_plans{1};
  std::vector<std::optional<Normal>> normal_recipes{1};
  std::vector<std::optional<TapRecipe>> tap_recipes{1};
  std::vector<std::vector<CoefficientWindow>> coefficient_plans{1};
  std::vector<StreamList> geometry_streams{1};
  std::vector<StreamList> prerequisite_runs{1};
  std::vector<program_stream::ScheduledKernel> program_stages;
  struct BiasLayout {program_partition::Requirement needs;};
  std::vector<std::optional<BiasLayout>> bias_layouts{1};
  bool bias_needed=false;
  void declare_bias_layout(size_t k){if(bias_needed)bias_layouts[k]=BiasLayout{program_stream::catalogue().select("parameter_pack",std::nullopt).needs};}
  const SplitRows* split_rows(size_t k)const{return splits[k]?&*splits[k]:nullptr;}
  void no_stage_work(size_t){}
  void schedule_input_copy(size_t){}  // optional copies: run_cat_copy_rows.py
''' + methods + r'''
};
program_stream::Stream stream(const std::string& mode,bool stats=false){
  program_stream::WindowSelectors fields{};
  if(!mode.empty())fields[program_stream::selector_index(mode)]=1;
  if(stats)fields[program_stream::selector_index("stats")]=1;
  return {"conv3x3w",mode.empty()?"conv":mode,"real arguments",fields};
}
auto normal(){return window_stream::require_program(window_stream::Normal{window_stream::Convolution{1,18,128,false,false,false,false}},program_stream::catalogue());}
auto split(){return window_stream::require_program(window_stream::Split{1,18,2,16},program_stream::catalogue());}
forward_row_values::Value internal_rows(){return {0,{},1,forward_row_values::Identity{}};}
bool accepted(const Exec& e,const StreamList& actual){
  try{program_stream::validate_schedule(e.program_stages,actual,program_stream::catalogue());return true;}
  catch(const std::invalid_argument&){return false;}
}
void declared(Exec& e,const StreamList& actual){
  e.declare_forward_schedule();assert(accepted(e,actual));
  const auto count=e.program_stages.size();e.declare_forward_schedule();assert(e.program_stages.size()==count);
}
int main(){
  auto& c=program_stream::catalogue();
SETUP
  c.validate();
  Handler conv{&Exec::declare_conv_program_stages},coefs{&Exec::declare_coef_program_stages},sum{&Exec::declare_sum_program_stages},max{&Exec::declare_max_program_stages},affine{&Exec::no_stage_work},missing;
  window_stream::InputLayouts rows{};rows[0]={128,1};
  StreamList lowered;add_stream(lowered,window_stream::describe(normal().recipe,rows));
  const auto main_stream=lowered.at(0),merge=stream("merge"),copy=stream("split"),reduce=stream("maxp");
  for(int64_t channels:{64,128,256,512}){
    const size_t blocks=size_t(Grid::blocks(channels));
    // An internal row source never needs a mover, and rejects one.
    Exec e;e.S[0].handler=&conv;e.cout[0]=channels;e.normal_recipes[0]=normal();e.source_plans[0][0]=internal_rows();
    declared(e,StreamList(blocks,main_stream));
    assert(!accepted(e,StreamList(blocks+1,main_stream)));
    if(blocks>1)assert(!accepted(e,StreamList(blocks-1,main_stream)));
    StreamList extra{merge};extra.insert(extra.end(),blocks,main_stream);assert(!accepted(e,extra));
    // A boundary source declares the mover, and its run count waits for the format.
    e.source_plans[0][0]=forward_row_values::PreparedInput{0};
    for(size_t runs:{0u,1u,3u}){
      StreamList moved(runs,merge);moved.insert(moved.end(),blocks,main_stream);declared(e,moved);
    }
    StreamList late(blocks,main_stream);late.push_back(merge);assert(!accepted(e,late));
    // Declared composite parts: a resize declares the mover, plain parts do not.
    e.S[0].parts=1;e.declared_parts[0]=std::vector<Geometry>{{32,1},{32,2}};
    StreamList resized{merge,merge};resized.insert(resized.end(),blocks,main_stream);declared(e,resized);
    e.declared_parts[0]=std::vector<Geometry>{{32,1},{32,1}};
    e.declare_forward_schedule();assert(!accepted(e,resized));
    // Unresolved parts stay open rather than meaning no work.
    e.declared_parts[0].reset();declared(e,resized);
    // Stride 2: only the declared producer splits, one run per input block.
    Exec strided;strided.S[0].handler=&conv;strided.cout[0]=channels;strided.s2[0]=true;
    strided.geometry_streams[0]={main_stream};
    strided.splits[0]=Exec::SplitRows{split(),int64_t(blocks),0};
    StreamList producer(blocks,copy);producer.insert(producer.end(),blocks,main_stream);declared(strided,producer);
    strided.splits[0]->producer=1;strided.declare_forward_schedule();
    assert(!accepted(strided,producer));assert(accepted(strided,StreamList(blocks,main_stream)));
    strided.splits[0].reset();declared(strided,StreamList(blocks,main_stream));
    // Transposed: four phase windows and one merge per output block.
    Exec transposed;transposed.S[0].handler=&conv;transposed.tc[0]=true;transposed.geometry_streams[0]={merge};
    transposed.tap_recipes[0]=Exec::TapRecipe{normal().needs,int64_t(blocks)};
    StreamList phases;for(size_t b=0;b<blocks;++b){phases.insert(phases.end(),4,main_stream);phases.push_back(merge);}
    declared(transposed,phases);
    std::swap(phases[0],phases[4]);assert(!accepted(transposed,phases));
    // Sum and max use their own recipes.
    Exec added;added.S[0].handler=&sum;added.cout[0]=channels;added.normal_recipes[0]=normal();declared(added,StreamList(blocks,main_stream));
    Exec pooled;pooled.S[0].handler=&max;pooled.mx[0]=true;pooled.cin[0]=channels;pooled.geometry_streams[0]={reduce};
    declared(pooled,StreamList(size_t(channels/64),reduce));
    pooled.splits[0]=Exec::SplitRows{split(),int64_t(blocks),0};
    StreamList pool_split(blocks,copy);pool_split.insert(pool_split.end(),size_t(channels/64),reduce);declared(pooled,pool_split);
    pooled.mx[0]=false;declared(pooled,{});
  }
  // Coefficient runs follow their consumer's declared placements.
  Exec bn;bn.S[0].handler=&coefs;bn.coef[0]={{0}};
  WindowStream d;d.groups=1;d.wp=18;d.chunks=d.coef=2;d.coef_slot=1;
  bn.coefficient_plans[0]={Exec::CoefficientWindow{coefficient_layout::matrix(1,2,2,10),d}};
  StreamList entry;add_stream(entry,d);
  declared(bn,StreamList(bn.coefficient_plans[0][0].layout.writes.size(),entry[0]));
  bn.coef[0].clear();bn.coefficient_plans[0].clear();declared(bn,{});
  // Prerequisites are separate submissions, declared before the main stream.
  Exec prerun;prerun.S[0].handler=&max;prerun.mx[0]=true;prerun.geometry_streams[0]={reduce};
  prerun.prerequisite_runs[0]={stream("phase"),stream("pool")};prerun.declare_forward_schedule();
  const auto kernels=prerun.declared_kernels();
  assert(kernels.size()==2+prerun.program_stages.size());
  assert(kernels[0].needs.capabilities==c.select(stream("phase")).needs.capabilities);
  assert(kernels[1].needs.capabilities==c.select(stream("pool")).needs.capabilities);
  assert(kernels.back().needs.capabilities==c.select(reduce).needs.capabilities);
  // Alignment names the declared kernel behind each stream, which is what lets
  // a submission split where the whole-step choice moves to another image.
  Exec aligned;aligned.S[0].handler=&conv;aligned.normal_recipes[0]=normal();
  aligned.source_plans[0][0]=forward_row_values::PreparedInput{0};aligned.declare_forward_schedule();
  assert((program_stream::align_schedule(aligned.program_stages,{merge,merge,main_stream},c)==std::vector<size_t>{0,0,1}));
  assert((program_stream::align_schedule(aligned.program_stages,{main_stream},c)==std::vector<size_t>{1}));
  // A source adapter must finish before the consuming kernel. Selection must
  // see both needs, and removing or moving the adapter is not a valid schedule.
  Exec projected;projected.S[0].handler=&sum;projected.normal_recipes[0]=normal();
  window_stream::Exports placed;placed.count=1;placed.channel_layout=true;
  auto adapter=window_stream::require_program(window_stream::Materialize{1,18,1,placed},c);
  projected.input_projections[0][1]=Exec::InputProjection{{{adapter}}};
  StreamList adapted;add_stream(adapted,window_stream::describe(adapter.recipe,{64,1}));
  adapted.push_back(main_stream);declared(projected,adapted);
  assert(!accepted(projected,{main_stream}));
  std::swap(adapted[0],adapted[1]);assert(!accepted(projected,adapted));
  projected.input_projections[0][1]->tiles.push_back({adapter});
  adapted={};add_stream(adapted,window_stream::describe(adapter.recipe,{64,1}));
  adapted.push_back(adapted.front());adapted.push_back(main_stream);declared(projected,adapted);
  assert(!accepted(projected,{adapted.front(),main_stream}));
  // Device bias conversion is an optional prefix, never a late write.
  Exec biased;biased.S[0].handler=&conv;biased.normal_recipes[0]=normal();
  biased.source_plans[0][0]=internal_rows();biased.bias_needed=true;
  program_stream::Stream bias_pack{"parameter_pack","bias","real arguments",{}};
  declared(biased,{bias_pack,main_stream});declared(biased,{bias_pack,bias_pack,main_stream});
  declared(biased,{main_stream});assert(!accepted(biased,{main_stream,bias_pack}));
  biased.bias_needed=false;biased.declare_forward_schedule();assert(!accepted(biased,{bias_pack,main_stream}));
  // Exact field conversion declares every init/gather/finish before its reader.
  Exec fields;fields.S[0].handler=&conv;fields.normal_recipes[0]=normal();fields.source_plans[0][0]=internal_rows();
  fields.field_rows_sources[0][0]=Exec::StateRowsSource{{c.select("parameter_pack",std::nullopt).needs}};
  program_stream::Stream state_rows{"parameter_pack","rows","real field phases",{}};
  declared(fields,{state_rows,state_rows,state_rows,main_stream});declared(fields,{main_stream});
  assert(!accepted(fields,{main_stream,state_rows}));
  fields.field_rows_sources[0][0].reset();fields.declare_forward_schedule();
  assert(!accepted(fields,{state_rows,main_stream}));
  // A stage with no kernel is declared as no work, unlike a missing handler.
  Exec act;act.S[0].handler=&affine;declared(act,{});
  act.S[0].handler=&missing;bool rejected=false;
  try{act.declare_forward_schedule();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
}
'''.replace("SETUP", catalogue_setup(catalogue(), "c"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schedule.cpp"
            path.write_text(source)
            binary = Path(directory) / "schedule"
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(path), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
