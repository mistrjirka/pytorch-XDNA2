"""Backward metadata must predict every emitted kernel before source preparation."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from xdna_train._designs.program_catalogue import catalogue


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
        methods = section("  void declare_window_program_stages(", "  void declare_upsample_geometry_streams(")
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
#include <cassert>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("missing handler");}while(false)
using StreamList=program_stream::StreamList;
using Need=program_partition::Requirement;
struct Grid {static int64_t blocks(int64_t c){return (c+127)/128;}};
using WindowStream=window_stream::Descriptor;
struct Exec;
struct Handler {void(Exec::*declare_program_stages)(size_t)=nullptr;};
struct Exec {
  size_t n_st=1;
  template<class T>std::vector<T> per_stage(T value=T{})const{return std::vector<T>(n_st,value);}
  struct InputPlan {bool standalone=false;bool upsample_stage()const{return standalone;}};
  struct Stage {InputPlan input_plan;};
  std::vector<Stage>S{1};
  std::vector<int64_t>cw{128};
  std::vector<const Handler*>stage_handlers{1};
  std::vector<StreamList>geometry_streams{1};
  std::vector<program_stream::ScheduledKernel>program_stages;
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
    const int blocks=Grid::blocks(channels);check(e,StreamList(blocks,main));
    // Attached computed/finished upsample prefixes run once, not per main block.
    for(bool computed:{false,true}){
      e.upsample_recipes[0]=Exec::UpsampleRecipe{computed?std::optional{tap(dx)}:std::nullopt,split(),blocks};
      StreamList actual;if(computed)actual.push_back(dx);actual.push_back(split_stream);
      actual.insert(actual.end(),blocks,main);check(e,actual);
    }
    e.upsample_recipes[0].reset();
    e.transposed_splits[0]=split();StreamList transposed{split_stream};transposed.insert(transposed.end(),blocks,main);check(e,transposed);e.transposed_splits[0].reset();
    {  // the dY's phases for the dW: the phase run in the split's place
      WindowStream d;d.groups=1;d.wp=18;d.chunks=2;d.in_cin=128;d.phase=16;
      e.transposed_phases[0]=program_stream::Required<WindowStream>{d,c.select("conv3x3w",d.selectors()).needs};
      StreamList run{{"conv3x3w",d.key(),d.args(),d.selectors()}};run.insert(run.end(),blocks,main);
      check(e,run);
      StreamList lost{split_stream};lost.insert(lost.end(),blocks,main);
      bool rejected=false;try{program_stream::validate_schedule(e.program_stages,lost,c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
      e.transposed_phases[0].reset();
    }
    auto phase=tap(sum);e.phase_recipes[0]=Exec::PhaseRecipe{{phase,phase,phase,phase},merge,blocks};
    StreamList phased;for(int b=0;b<blocks;++b){phased.insert(phased.end(),4,sum);phased.push_back(merge);}phased.insert(phased.end(),blocks,main);check(e,phased);e.phase_recipes[0].reset();
    for(int selections:{4,9}){
      std::vector<decltype(tap(sum))> sums;if(selections==9)sums.assign(3,tap(sum));
      e.pool_recipes[0]=Exec::PoolRecipe{tap(select),selections,sums,merge};
      StreamList pooled(selections,select);if(selections==9)pooled.insert(pooled.end(),3,sum);pooled.push_back(merge);pooled.insert(pooled.end(),blocks,main);check(e,pooled);
    }
    e.pool_recipes[0].reset();e.stage_handlers[0]=&bn;e.geometry_streams[0]={coef,materialize};
    StreamList reduced;for(int b=0;b<blocks;++b){reduced.push_back(coef);reduced.push_back(materialize);}check(e,reduced);
    e.stage_handlers[0]=&up;e.S[0].input_plan.standalone=true;e.geometry_streams[0]={sum};
    for(bool computed:{false,true}){
      e.upsample_recipes[0]=Exec::UpsampleRecipe{computed?std::optional{tap(dx)}:std::nullopt,split(),blocks};
      StreamList expanded;for(int b=0;b<blocks;++b){if(computed)expanded.push_back(dx);expanded.push_back(split_stream);expanded.push_back(sum);}check(e,expanded);
    }
  }
  Exec e;e.stage_handlers[0]=&bn;e.geometry_streams[0]={coef,materialize};check(e,{coef,materialize});
  for(StreamList bad:{StreamList{coef},StreamList{materialize,coef},StreamList{coef,main}}){
    bool rejected=false;try{program_stream::validate_schedule(e.program_stages,bad,c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  e.program_stages[0].needs.profile="foreign";bool rejected=false;try{program_stream::validate_schedule(e.program_stages,{coef,materialize},c);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  e.stage_handlers[0]=&missing;rejected=false;try{e.declare_program_schedule();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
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
