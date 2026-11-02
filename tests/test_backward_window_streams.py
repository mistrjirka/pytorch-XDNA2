"""Declared internal inputs can lower complete non-epilogue windows early."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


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
        descriptor = section("struct WindowStream {", "\nvoid add_stream(")
        widths = section("  static bool narrow(", "  // Groups of a conv stream")
        geometry = section("  WindowStream conv(", "  // The sum stage of two")
        methods = section("  WindowStream describe_window(", "  void lower_window(")
        source = r'''
#include "backward_stage.h"
#include "window_inputs.h"
#include <algorithm>
#include <cassert>
#include <string>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("undeclared mask");}while(false)
''' + descriptor + r'''
struct Grid {
  int64_t groups=2,wp=18;
''' + widths + r'''
  int64_t conv_groups(int64_t c)const{return narrow(c)?4:groups;}
''' + geometry + r'''
};
struct Entry {std::string key,arguments;WindowStream descriptor;};
void add_stream(std::vector<Entry>& entries,const WindowStream& s){entries.push_back({s.key(),s.args(),s});}
struct Exec;
struct Handler {bool epilogue=false;WindowStream(Exec::*describe_window)(size_t,int64_t,int64_t)=nullptr;};
struct Exec {
  size_t n_st=1;Grid g;
  std::vector<BackwardStage> S{1};
  std::vector<int64_t> cw{128},cdy{256};
  std::vector<const Handler*> stage_handlers{1};
  std::vector<bool> internal_inputs_declared{true};
  std::vector<window_inputs::Inputs> inputs{1};
  std::vector<std::vector<Entry>> geometry_streams{1};
''' + methods + r'''
};
int main(){
  Handler window{false,&Exec::describe_window},epilogue{true,&Exec::describe_window},other;
  using namespace window_inputs;
  for(int64_t width:{64,128,256})for(bool dense_prologue:{false,true})for(bool identity:{false,true}){
    Exec e;e.stage_handlers[0]=&window;e.cw[0]=width;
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
    e.declare_internal_window_streams();assert(e.geometry_streams[0].empty());
    e.internal_inputs_declared[0]=true;e.stage_handlers[0]=&epilogue;
    e.declare_internal_window_streams();assert(e.geometry_streams[0].empty());
    const auto masked=e.describe_window(0,256,128);assert(masked.epilogue==256 && masked.epi_dot==128);
    bool rejected=false;try{e.describe_window(0,0,0);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
    e.stage_handlers[0]=&other;e.declare_internal_window_streams();assert(e.geometry_streams[0].empty());
  }
  Exec transposed;transposed.stage_handlers[0]=&window;
  transposed.S[0].input_plan.recipe=backward_inputs::TransposedSplit{gradient_source::dx_operands(17)};
  transposed.declare_internal_window_streams();
  const auto& split=transposed.geometry_streams[0].at(0).descriptor;
  assert(split.chunks==8 && split.in_cin==512 && split.prologue==30 && split.kernel==4);
  assert(split.classes==std::vector<int64_t>({0,2,2,2,2}));
}
'''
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
