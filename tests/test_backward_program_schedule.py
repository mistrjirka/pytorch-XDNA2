"""Backward metadata must predict every emitted kernel before source preparation."""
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


class BackwardProgramScheduleTest(unittest.TestCase):
    def test_actual_declaration_order_without_sources_and_late_mismatch_rejection(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()

        def section(start, stop):
            at = native.index(start)
            return native[at:native.index(stop, at)]

        records = section("  using MatrixRecipe =", "  std::vector<window_inputs::Inputs> inputs")
        methods = section("  WindowStream bn_bias_fold(", "  struct ExactBnCopy")
        methods += section("  void declare_window_program_stages(", "  WindowStream describe_upsample_geometry(")
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
#include <cassert>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("missing handler");}while(false)
using StreamList=program_stream::StreamList;
using Need=program_partition::Requirement;
struct Grid {
  static int64_t blocks(int64_t c){return (c+127)/128;}
  static int64_t bw(int64_t c){return c<=64?64:128;}
};
// Mirrors bn_gradient_plan::supported_saved_channels (its header chain pulls
// in torch, which this probe must not include); the probe never links the
// native one, it only needs the same admission predicate.
namespace bn_gradient_plan { inline bool supported_saved_channels(int64_t channels) {
  return channels>0 && channels<=128 && !(channels&1);
} }
using WindowStream=window_stream::Descriptor;
void add_stream(StreamList& streams,const WindowStream& s){streams.push_back({"conv3x3w",s.key(),s.args(),s.selectors()});}
struct Exec;
struct Handler {void(Exec::*declare_program_stages)(size_t)=nullptr;};
struct Exec {
  size_t n_st=1;
  template<class T>std::vector<T> per_stage(T value=T{})const{return std::vector<T>(n_st,value);}
  struct InputPlan {bool standalone=false;bool upsample_stage()const{return standalone;}};
  struct Stage {InputPlan input_plan;};
  std::vector<Stage>S{1};
  std::vector<int64_t>cw{128};
  std::vector<int64_t>cw_r{0};  // never set here; narrow packs stay off
  std::vector<std::vector<int>>bn_narrows{1};  // never populated here; per-narrow packs are constant
  std::vector<bool>bn_bias{false};
  std::vector<const Handler*>stage_handlers{1};
  std::vector<StreamList>geometry_streams{1};
  std::vector<program_stream::ScheduledKernel>program_stages;
  struct ProjectionTile {program_stream::Required<window_stream::Materialize>work;};
  struct Projection {std::vector<ProjectionTile> tiles;};
  struct SavedProjection {Projection format;};
  struct SavedProjections {std::optional<SavedProjection>gradient,input,buffer;};
  std::vector<SavedProjections>saved_projections{1};
  struct StateRowsRead {Need needs;};
  struct StateRowsSource {StateRowsRead declaration;};
  std::vector<std::vector<StateRowsSource>>field_rows_sources{1};
  std::vector<std::vector<int>>canonical_rows_sources{1};  // never populated here; one copy stage per source
  struct RawRowsSource {StateRowsRead declaration;};
  std::vector<std::vector<std::pair<int,RawRowsSource>>>raw_rows_sources{1};
''' + records + methods + r'''
};
program_stream::Stream stream(const std::string& mode,bool pro=false,bool epi=false){
  program_stream::WindowSelectors fields{};
  if(!mode.empty())fields[program_stream::selector_index(mode)]=1;
  fields[program_stream::selector_index("prologue")]=pro;
  fields[program_stream::selector_index("epilogue")]=epi?128:0;
  return {"conv3x3w",mode.empty()?"conv":mode,"real arguments",fields};
}
auto matrix(const program_stream::Stream& s){
  return window_stream::require_program(window_stream::MatrixRows{1,18,false,program_stream::window_features(*s.selectors)},program_stream::catalogue());
}
auto tap(const program_stream::Stream& s){
  const auto pro=(*s.selectors)[program_stream::selector_index("prologue")];
  return window_stream::require_program(window_stream::TapRows{
    {1,18,false,program_stream::window_features(*s.selectors)}, {window_stream::InputRows{0,1,0}},pro,0},program_stream::catalogue());
}
auto split(){return window_stream::require_program(window_stream::Split{1,18,2,16},program_stream::catalogue());}
void check(Exec& e,const StreamList& actual){
  e.declare_program_schedule();
  program_stream::validate_schedule(e.program_stages,actual,program_stream::catalogue());
  const auto count=e.program_stages.size();e.declare_program_schedule();assert(e.program_stages.size()==count);
}
int main(){
  auto& c=program_stream::catalogue();
SETUP
  c.validate();
  Handler window{&Exec::declare_window_program_stages},bn{&Exec::declare_bn_program_stages},up{&Exec::declare_upsample_program_stages},missing;
  const auto main=stream("",true,true),dx=stream(""),select=stream("",true,true),sum=stream("",true),merge=stream("merge"),split_stream=stream("split"),coef=stream("coef"),materialize=stream("mat");
  for(int64_t channels:{64,128,256,512}){
    Exec e;e.cw[0]=channels;e.stage_handlers[0]=&window;e.matrix_recipes[0]=matrix(main);
    const int blocks=Grid::blocks(channels);check(e,StreamList(1,main));
    // Attached computed/finished upsample prefixes run once, not per main block.
    for(bool computed:{false,true}){
      e.upsample_recipes[0]=Exec::UpsampleRecipe{computed?std::optional{tap(dx)}:std::nullopt,split(),blocks};
      StreamList actual;if(computed)actual.push_back(dx);actual.push_back(split_stream);
      actual.push_back(main);check(e,actual);
    }
    e.upsample_recipes[0].reset();
    e.transposed_splits[0]=split();StreamList transposed{split_stream,main};check(e,transposed);e.transposed_splits[0].reset();
    const program_stream::Stream dual{"compact_phase_split","compact_phase_split:b8_h128_w128",
        "--batch 8 --height 128 --width 128",std::nullopt};
    e.compact_splits[0]=dual;check(e,{dual,main});e.compact_splits[0].reset();
    {  // the dY's phases for the dW: the phase run in the split's place
      WindowStream d;d.groups=1;d.wp=18;d.chunks=2;d.in_cin=128;d.phase=16;
      e.transposed_phases[0]=program_stream::Required<WindowStream>{d,c.select("conv3x3w",d.selectors()).needs};
      StreamList run{{"conv3x3w",d.key(),d.args(),d.selectors()}};run.push_back(main);
      check(e,run);
      StreamList lost{split_stream};lost.insert(lost.end(),blocks,main);
      bool rejected=false;try{program_stream::validate_schedule(e.program_stages,lost,c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
      e.transposed_phases[0].reset();
    }
    auto phase=tap(sum);e.phase_recipes[0]=Exec::PhaseRecipe{{phase,phase,phase,phase},merge,blocks};
    // One replayed template per phase plus the merge, then one main stream:
    // each replayed wave moves identical bytes to identical addresses as the
    // per-block streams it replaces.
    StreamList phased;for(int b=0;b<4;++b){phased.push_back(sum);}phased.push_back(merge);phased.push_back(main);check(e,phased);e.phase_recipes[0].reset();
    for(int selections:{4,9}){
      std::vector<decltype(tap(sum))> sums;if(selections==9)sums.assign(3,tap(sum));
      e.pool_recipes[0]=Exec::PoolRecipe{tap(select),selections,sums,merge,1};
      // One replayed select/sum set and merge, then one main stream.
      StreamList pooled(selections,select);if(selections==9)pooled.insert(pooled.end(),3,sum);pooled.push_back(merge);pooled.push_back(main);check(e,pooled);
    }
    e.pool_recipes[0].reset();e.stage_handlers[0]=&bn;e.geometry_streams[0]={coef,materialize};
    // One replayed coef template and one replayed sum, not per-block streams.
    StreamList reduced{coef,materialize};check(e,reduced);
    e.stage_handlers[0]=&up;e.S[0].input_plan.standalone=true;e.geometry_streams[0]={sum};
    for(bool computed:{false,true}){
      e.upsample_recipes[0]=Exec::UpsampleRecipe{computed?std::optional{tap(dx)}:std::nullopt,split(),blocks};
      StreamList expanded;if(computed)expanded.push_back(dx);expanded.push_back(split_stream);expanded.push_back(sum);check(e,expanded);
    }
  }
  Exec ordered_bias;ordered_bias.stage_handlers[0]=&bn;ordered_bias.geometry_streams[0]={coef,materialize};
  ordered_bias.bn_bias[0]=true;
  StreamList ordered{coef,materialize};add_stream(ordered,ordered_bias.bn_bias_fold(0));
  check(ordered_bias,ordered);
  assert(ordered_bias.program_stages.back().keep_with_previous);
  Exec e;e.stage_handlers[0]=&bn;e.geometry_streams[0]={coef,materialize};check(e,{coef,materialize});
  for(StreamList bad:{StreamList{coef},StreamList{materialize,coef},StreamList{coef,main}}){
    bool rejected=false;try{program_stream::validate_schedule(e.program_stages,bad,c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  e.program_stages[0].needs.profile="foreign";bool rejected=false;try{program_stream::validate_schedule(e.program_stages,{coef,materialize},c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  e.stage_handlers[0]=&missing;rejected=false;try{e.declare_program_schedule();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  Exec projected;projected.stage_handlers[0]=&window;projected.matrix_recipes[0]=matrix(main);
  window_stream::Exports exports;exports.count=1;exports.channel_layout=true;
  auto projection=window_stream::require_program(window_stream::Materialize{1,18,1,exports},c);
  const auto descriptor=window_stream::describe(projection.recipe,{64,1});
  projected.saved_projections[0].input=Exec::SavedProjection{{{{projection}}}};
  check(projected,{{"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},main});
  projected.saved_projections[0].buffer=Exec::SavedProjection{{{{projection}}}};
  check(projected,{{"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},
                   {"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},main});
  projected.saved_projections[0].gradient=Exec::SavedProjection{{{{projection}}}};
  check(projected,{{"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},
                   {"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},
                   {"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},main});
  projected.saved_projections[0].gradient->format.tiles.push_back({projection});
  // The gradient's two identical tiles replay as one stream, not two.
  check(projected,{{"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},
                   {"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},
                   {"conv3x3w",descriptor.key(),descriptor.args(),descriptor.selectors()},main});
  // Projection stages are optional (they cover a variable replay count), so
  // an absent projection is not caught; a missing exact main stage still is.
  bool lost_main=false;try{program_stream::validate_schedule(projected.program_stages,{},c);}
    catch(const std::invalid_argument&){lost_main=true;}assert(lost_main);
  Exec fields;fields.stage_handlers[0]=&window;fields.matrix_recipes[0]=matrix(main);
  fields.field_rows_sources[0].push_back(Exec::StateRowsSource{{c.select("parameter_pack",std::nullopt).needs}});
  const program_stream::Stream field{"parameter_pack","rows","real field phases",{}};
  check(fields,{field,field,field,main});check(fields,{main});
  bool late=false;try{program_stream::validate_schedule(fields.program_stages,{main,field},c);}
    catch(const std::invalid_argument&){late=true;}assert(late);
  Exec empty;empty.n_st=0;check(empty,{});
}
'''.replace("SETUP", catalogue_setup(catalogue(), "c"))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "schedule.cpp", Path(folder) / "schedule"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
