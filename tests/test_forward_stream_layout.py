"""Internal forward streams lower from metadata before source buffers exist."""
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


class ForwardStreamLayoutTest(unittest.TestCase):
    def test_actual_declaration_constructors_and_late_layout_validation(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        begin = native.index("  static bool narrow(")
        widths = native[begin:native.index("  // Groups of a conv stream", begin)]
        begin = native.index("  WindowStream conv(")
        geometry = native[begin:native.index("  // An output buffer", begin)]
        begin = native.index("  window_stream::Normal describe_conv_recipe(")
        methods = native[begin:native.index("  void streams_conv(", begin)]
        begin = native.index("  void streams_cat_conv(")
        composite = native[begin:native.index("  window_stream::Normal describe_conv_recipe(", begin)]
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
using WindowStream=window_stream::Descriptor;
#include "forward_row_values.h"
#include "row_declarations.h"
#include <array>
#include <atomic>
#include <cassert>
#include <string>
#include <vector>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("layout mismatch");}while(false)

using InputLayouts=std::array<forward_row_values::InputLayout,2>;
enum class LayoutContract {Internal,Conditional};
struct Exec;
struct Handler {window_stream::Normal(Exec::*describe_normal_recipe)(size_t)=nullptr;};
struct Grid {
  int64_t groups=2,wp=18,gs=3,m_total=324,read_rows=324,B=2,H=16;
''' + widths + r'''
  int64_t conv_groups(int64_t c)const{return narrow(c)?4:groups;}
''' + geometry + r'''
};
void add_stream(std::vector<WindowStream>& list,const WindowStream& stream){list.push_back(stream);}
std::atomic<uint64_t> g_declared_forward_windows{0},g_declared_forward_boundary_windows{0};
struct Exec {
  struct Stage {const Handler* handler=nullptr;int64_t combine=0;std::string scalar;};
  struct Source {std::vector<int> at;int64_t rs=0;};
  struct Part {int64_t c;Source src;bool merged;};
  struct MergeRun {const Part* part;size_t b,stream;};
  std::vector<std::vector<Part>> parts{1};
  std::vector<int64_t> part_chunks{0};
  std::vector<MergeRun> merge_runs;
  std::vector<WindowStream> stream;
  std::vector<std::vector<size_t>> sk{1};
  using NormalRecipe=program_stream::Required<window_stream::Normal>;
  struct NormalWindow {InputLayouts inputs;WindowStream descriptor;LayoutContract contract=LayoutContract::Internal;
    std::array<std::optional<row_declarations::Output>,2> publications;};
  size_t n_st=1,count=1;
  Grid g;
  std::vector<Stage> S{1};
  std::vector<int64_t> cin{256},cout{128};
  std::vector<bool> bias{false},k1{false},stats{false};
  std::vector<std::array<std::optional<forward_row_values::Source>,2>> source_plans{1};
  std::vector<std::array<Source,2>> src{1};
  std::vector<std::optional<NormalRecipe>> normal_recipes{1};
  std::vector<std::optional<NormalWindow>> normal_windows{1};
  std::vector<window_stream::Exports> export_recipes{1};
  std::vector<std::vector<int>> exports{1};
  std::vector<std::optional<WindowStream>> export_streams{1};
  std::shared_ptr<const step_graph::Dataflow> provenance;
  size_t source_count(size_t)const{return count;}
  void streams_input_copy(size_t){}  // a copy needs runtime buffers (run_cat_copy_rows.py)
''' + methods + composite + r'''
};
int main(){
  auto& c=program_stream::catalogue();
SETUP
  c.validate();
  for(size_t field=0;field<program_stream::kWindowFields.size();++field){
    program_stream::WindowSelectors selection{};selection[field]=1;
    WindowStream stream;stream.in_cin=256;stream.chunks=4;stream.apply_selectors(selection);
    assert(stream.selectors()==selection && stream.in_cin==256 && stream.chunks==4);
  }
  Handler conv{&Exec::describe_conv_recipe},sum{&Exec::describe_sum_recipe},opaque;
  static_assert(!std::is_default_constructible_v<window_stream::Normal>);
  const std::vector<std::vector<Exec::Part>> layouts{
    {{128,{{1},128},false}},
    {{32,{{1},64},false},{32,{{2},64},false},{32,{{3},64},false}},
    {{256,{{1,2},128},true},{32,{{3},64},false}}};
  for(const auto& parts:layouts)for(int64_t output:{64,128,256})for(bool bias:{false,true})for(bool stats:{false,true}){
    Exec e;e.S[0].handler=&conv;e.parts[0]=parts;e.cout[0]=output;e.bias[0]=bias;e.stats[0]=stats;
    int64_t channels=0;size_t merges=0;
    std::vector<std::pair<int64_t,int64_t>> sources;
    for(const auto& part:e.parts[0]){
      channels+=part.c;e.part_chunks[0]+=Grid::pad(part.c)/64;
      const int64_t chunks=Grid::pad(part.c)/64/int64_t(part.src.at.size());
      for(size_t block=0;block<part.src.at.size();++block)sources.emplace_back(chunks,part.src.rs);
      if(part.merged)merges+=part.src.at.size();
    }
    e.cin[0]=Grid::pad(channels);e.declare_normal_recipes();assert(e.stream.empty());
    e.stats[0]=!stats; // The primitive owns its declared statistics requirement.
    e.streams_cat_conv(0);
    assert(e.stream.size()==merges+size_t(Grid::blocks(output)) && e.merge_runs.size()==merges);
    if(bias)sources.emplace_back(1,64);
    for(size_t block=0;block<size_t(Grid::blocks(output));++block){
      const auto& matrix=e.stream[merges+block];assert(e.sk[0][block]==merges+block);
      assert(matrix.groups==(output==64?4:2) && matrix.wp==18 && matrix.narrow==(output==64) && matrix.stats==stats);
      assert(matrix.chunks==e.part_chunks[0]+int(bias) && matrix.in_cin==0 && matrix.srcs==sources && matrix.prologue==1 && matrix.kernel==0);
      if(bias)assert(matrix.classes==std::vector<int64_t>({e.part_chunks[0],1,0,0,0}));
      else assert(matrix.classes.empty());
    }
    size_t index=0;
    for(const auto& part:e.parts[0])for(size_t block=0;block<part.src.at.size();++block){
      if(!part.merged)continue;
      const auto& run=e.merge_runs[index];const auto& merge=e.stream[index];
      assert(run.part==&part && run.b==block && run.stream==index);
      assert(merge.merge==16 && merge.wp==18 && merge.groups==2 && merge.chunks==part.src.rs/64);
      ++index;
    }
  }

  for(int64_t output:{64,128})for(bool bias:{false,true}){
    Exec composite;composite.S[0].handler=&conv;composite.cout[0]=output;composite.bias[0]=bias;
    composite.parts[0]={{32,{{1},64},false},{32,{{2},64},false}};
    composite.part_chunks[0]=2;composite.cin[0]=64;
    composite.export_recipes[0].count=3;composite.export_recipes[0].channel_layout=true;
    composite.exports[0]={0,1};
    composite.declare_normal_recipes();composite.streams_cat_conv(0);
    assert(composite.export_streams[0]);
    const auto& tagged=composite.stream[0];
    assert(tagged.exports==3 && tagged.channel_layout && tagged.chunks==2+int(bias));
    assert(tagged.key()==composite.export_streams[0]->key());
    assert(composite.normal_recipes[0]->needs.capabilities.count("window/fragment/channel_layout"));
  }
  const auto rows=window_inputs::output_rows(18,324,128,51200,204800);assert(rows);
  for(int64_t channels:{64,128,256})for(bool bias:{false,true})for(bool k1:{false,true})for(bool stats:{false,true}){
    Exec e;e.S[0].handler=&conv;e.cin[0]=channels;e.cout[0]=channels;
    e.bias[0]=bias;e.k1[0]=k1;e.stats[0]=stats;
    const size_t blocks=channels>128?2:1;
    const int64_t stride=channels==64?64:128;
    auto layout=*rows;layout.row_stride=stride;
    e.source_plans[0][0]=forward_row_values::Value{0,layout,blocks,forward_row_values::Identity{}};
    const auto before=g_declared_forward_windows.load();
    e.declare_normal_windows();assert(e.normal_windows[0] && e.src[0][0].at.empty());
    const auto requirements=e.normal_recipes[0]->needs;
    assert(requirements.profile==c.target+"/"+c.profile);
    assert(requirements.capabilities.count("window/engine/conv") && requirements.capabilities.count("window/fragment/prologue"));
    assert(bool(requirements.capabilities.count("window/fragment/stats"))==stats);
    assert(g_declared_forward_windows==before); // Declared, not yet consumed.
    const auto planned=e.normal_windows[0]->descriptor;
    assert(planned.chunks==channels/64+int(bias) && planned.narrow==(channels==64) && planned.stats==stats);
    assert(planned.prologue==(k1?2:1));
    assert(planned.groups==(channels==64?4:2) && planned.wp==18);
    if(blocks==1 && !bias)assert(planned.in_cin==stride && planned.srcs.empty());
    else{assert(planned.in_cin==0 && planned.srcs.size()==blocks+size_t(bias));
      for(size_t i=0;i<blocks;++i)assert(planned.srcs[i]==std::make_pair(channels/int64_t(blocks)/64,stride));
      if(bias)assert(planned.srcs.back()==std::make_pair(int64_t(1),int64_t(64)));}
    if(k1)assert(planned.classes==std::vector<int64_t>({0,channels/64+int(bias),0,0,0}));
    else if(bias)assert(planned.classes==std::vector<int64_t>({channels/64,1,0,0,0}));
    else assert(planned.classes.empty());
    e.src[0][0].rs=stride;e.src[0][0].at.resize(blocks);
    const auto bound=e.normal_window(0);assert(bound.key()==planned.key() && bound.args()==planned.args());
    e.g.wp=38;e.cin[0]=64;
    InputLayouts original{{{stride,blocks},{}}};
    const auto retained=e.describe_normal_window(0,original);
    assert(retained.key()==planned.key() && retained.args()==planned.args());
    e.g.wp=18;e.cin[0]=channels;
    assert(g_declared_forward_windows==before+1);
    for(bool block_count:{false,true}){
      if(block_count)e.src[0][0].at.push_back(0);else e.src[0][0].rs+=64;
      bool rejected=false;try{e.normal_window(0);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
      assert(g_declared_forward_windows==before+1);
      e.src[0][0].rs=stride;e.src[0][0].at.resize(blocks);
    }
    // Unknown boundary and prepared formats are not inferred from live/future rows.
    for(int external=0;external<3;++external){
      e.normal_windows[0].reset();
      e.source_plans[0][0].reset();
      if(external==0)e.source_plans[0][0]=forward_row_values::Argument{7,0};
      if(external==1)e.source_plans[0][0]=forward_row_values::PreparedInput{0};
      e.declare_normal_windows();assert(!e.normal_windows[0] && e.normal_recipes[0]);
      assert(e.normal_recipes[0]->needs.profile==requirements.profile && e.normal_recipes[0]->needs.capabilities==requirements.capabilities);
      const auto fallback=e.normal_window(0);assert(fallback.key()==planned.key() && fallback.args()==planned.args());
      assert(g_declared_forward_windows==before+1);
    }
  }
  Exec e;e.S[0].handler=&sum;e.count=2;e.cin[0]=e.cout[0]=128;
  e.source_plans[0][0]=forward_row_values::Value{0,*rows,1,forward_row_values::Activation{0.2f}};
  auto pool=*rows;pool.row_stride=256;
  e.source_plans[0][1]=forward_row_values::Value{1,pool,1,forward_row_values::Identity{}};
  e.declare_normal_windows();assert(e.normal_windows[0]);
  const auto planned=e.normal_windows[0]->descriptor;
  assert(e.normal_recipes[0]->needs.capabilities==std::set<std::string>({"window/engine/sum","window/fragment/prologue"}));
  assert(planned.add==2 && planned.groups==3 && planned.prologue==1 && planned.chunks==2);
  assert((planned.srcs==std::vector<std::pair<int64_t,int64_t>>{{2,128},{2,256}}));
  e.src[0][0].rs=128;e.src[0][0].at.resize(1);e.src[0][1].rs=256;e.src[0][1].at.resize(1);
  assert(e.normal_window(0).key()==planned.key());
  e.normal_windows[0].reset();e.source_plans[0][1]=forward_row_values::Argument{7,1};
  e.declare_normal_windows();assert(!e.normal_windows[0]); // One unknown operand keeps the whole stream late.
  e.S[0].handler=&opaque;e.declare_normal_windows();assert(!e.normal_windows[0]);
  e.S[0].handler=&conv;e.count=0;e.declare_normal_windows();assert(!e.normal_windows[0]);
  // An earlier declared producer supplies a conditional layout, without a tensor lookup.
  Exec global;global.S[0].handler=&conv;
  global.source_plans[0][0]=forward_row_values::Argument{1,0};
  step_graph::Tensor view;view.sid=7;view.dtype="BFloat16";view.sizes={1,256,16,16};view.strides={65536,256,16,1};
  step_graph::Dataflow flow;flow.writes.resize(2);flow.reads.resize(2);
  flow.writes[0].push_back({view,step_graph::Output{0}});flow.reads[1].push_back({view,{0,{}},0});
  global.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  row_declarations::Table table;table.declare({0,0},{view,{0,*rows,2,forward_row_values::Identity{}}});
  global.declare_normal_recipes();
  global.declare_global_windows(table);assert(global.normal_windows[0]);
  assert(global.normal_windows[0]->contract==LayoutContract::Conditional && global.src[0][0].at.empty());
  global.src[0][0].rs=128;global.src[0][0].at.resize(2);
  const auto boundary_before=g_declared_forward_boundary_windows.load();
  const auto global_plan=global.normal_window(0);assert(global_plan.srcs.size()==2 && global_plan.in_cin==0);
  assert(g_declared_forward_boundary_windows==boundary_before+1);
  global.src[0][0].rs=256;global.src[0][0].at.resize(1);
  const auto materialized=global.normal_window(0);assert(materialized.in_cin==256 && materialized.srcs.empty());
  assert(g_declared_forward_boundary_windows==boundary_before+1); // Changed formats are not counted as validated use.
  global.normal_windows[0].reset();flow.writes[0][0].origin=step_graph::Output{1};
  global.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  global.declare_global_windows(table);assert(!global.normal_windows[0]);
  // A mutation's full value is not output zero. Its format can still feed a
  // later normal window, without inventing a saved-output publication key.
  auto written_view=view;written_view.xdna=true;
  flow.writes[0][0]={written_view,step_graph::Argument{0,{}}};flow.reads[1][0].view=written_view;
  global.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  row_declarations::Table written;
  written.declare_written(flow,0,{written_view,{0,*rows,2,forward_row_values::Identity{}}});
  global.declare_global_windows(written);assert(global.normal_windows[0]);
  assert(!global.normal_windows[0]->publications[0]);
  global.normal_windows[0].reset();flow.reads[1][0].producer=1;
  global.provenance=std::make_shared<const step_graph::Dataflow>(flow);
  global.declare_global_windows(written);assert(!global.normal_windows[0]);
  Exec missing;missing.S[0].handler=&opaque;
  bool missing_recipe=false;try{missing.describe_normal_window(0,InputLayouts{});}catch(const std::bad_optional_access&){missing_recipe=true;}assert(missing_recipe);
  program_stream::WindowSelectors prologue{};prologue[program_stream::selector_index("prologue")]=16;
  window_stream::MatrixRows matrix{1,18,false,program_stream::window_features(prologue)};
  bool reordered=false;try{window_stream::TapRows invalid(matrix,{window_stream::InputRows{0,2,4},window_stream::FixedRows{1,64,0}},16,4);}
  catch(const std::runtime_error&){reordered=true;}assert(reordered);
  bool missing_input=false;try{
    window_stream::TapRows tap(matrix,{window_stream::InputRows{3,2,4}},16,0);
    window_stream::describe(tap,InputLayouts{});
  }catch(const std::out_of_range&){missing_input=true;}assert(missing_input);
  const window_stream::Convolution primitive{2,18,256,false,false,false,false};
  for(InputLayouts invalid : {InputLayouts{},InputLayouts{{{128,3},{}}},InputLayouts{{{0,2},{}}},InputLayouts{{{64,1},{}}}}) {
    bool rejected=false;try{window_stream::describe(primitive,invalid);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  }
  bool bad_geometry=false;try{window_stream::Sum invalid(1,18,32);}catch(const std::runtime_error&){bad_geometry=true;}assert(bad_geometry);
  bool unknown_rows=false;try{window_stream::describe(window_stream::Sum{1,18,128},InputLayouts{});}catch(const std::runtime_error&){unknown_rows=true;}assert(unknown_rows);
}
'''.replace('SETUP', catalogue_setup(catalogue()))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "streams.cpp", Path(folder) / "streams"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
