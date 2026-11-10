"""Geometry-complete forward descriptors need no prepared sources or buffers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from xdna_train._designs.program_catalogue import catalogue


class ForwardGeometryStreamsTest(unittest.TestCase):
    def test_actual_coefficient_and_prerequisite_declarations(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        def section(start, stop):
            at = native.index(start)
            return native[at:native.index(stop, at)]
        widths = section("  static bool narrow(", "  // Groups of a conv stream")
        coefficient = section("  void declare_coefficient_layouts()", "  bool prepare_metadata()")
        prerequisites = section("  void prerequisite_streams()", "  bool load_programs()")
        geometry = section("  WindowStream conv(", "  // An output buffer")
        forward = section("  void streams_tconv(", "  void streams_s2(")
        forward += section("  SplitRows describe_split_rows(", "  void declare_auxiliary()")
        forward += section("  void emit_split(size_t", "  // The prologue object of chunk")
        forward += section("  void declare_max_geometry_streams(", "  void streams_max(")
        backward = section("  void declare_upsample_geometry_streams(", "  void lower_upsample(")
        backward += section("  void declare_bn_geometry_streams(", "  void lower_bn(")
        phases = section("  void declare_phase_recipe(", "  bool prepare_metadata()")
        phases += section("  void emit_phase_windows(", "  void emit_pool_windows(")
        up = section("  void declare_source_prerequisites(", "  const row_declarations::Declaration* declared_rows(")
        up += section("  void emit_up_dx(", "  // Per stage variant (Epi mask and rows,")
        pools = section("  void declare_pool_recipe(", "  void declare_source_prerequisites(")
        pools += section("  static std::vector<Pool3Term> pool3_terms(", "  void emit_phase_windows(")
        pools += section("  void emit_pool_windows(", "  void emit_up_dx(")
        up += section("  void lower_upsample(", "  void declare_bn_geometry_streams(")
        source = r'''
#include "program_stream.h"
#include "window_stream.h"
using WindowStream=window_stream::Descriptor;
#include "coefficient_layout.h"
#include "backward_stage.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("missing coefficient destination");}while(false)

struct Grid {
''' + widths + r'''
  int64_t groups=2,wp=18,gs=3,B=2,H=16,read_rows=324;
  int64_t conv_groups(int64_t c)const{return narrow(c)?4:groups;}
''' + geometry + r'''
};
constexpr int kStride2Phases[4][2]={{0,0},{0,1},{1,0},{1,1}};
struct Entry {std::string key;WindowStream descriptor;};
using StreamList=std::vector<Entry>;
void add_stream(std::vector<Entry>& list,const WindowStream& s){list.push_back({s.key(),s});}
struct Tensor {std::array<int64_t,4> shape;size_t identity=0;int64_t size(size_t i)const{return shape.at(i);}bool is_same(const Tensor& other)const{return identity==other.identity;}};
struct Node {Tensor input;};
const Tensor* tensor_arg(const Node& n,size_t index){assert(index==0);return &n.input;}
struct Exec;
struct Handler {coefficient_layout::Plan(Exec::*coefficient_destination)(size_t,int64_t,int64_t,int64_t)=nullptr;};
struct Exec {
  struct SplitRows {size_t bytes;program_stream::Required<window_stream::Split> split;int64_t blocks;size_t producer;};
  struct PhaseRows {Grid source;int64_t read_rows;size_t bytes,written;size_t producer;};
  struct CoefficientWindow {coefficient_layout::Plan layout;WindowStream descriptor;};
  struct TapRecipe {window_stream::TapRows recipe;program_partition::Requirement needs;int64_t blocks;};
  struct Source {std::vector<int> at;int64_t rs;};
  struct TConvRuns {std::optional<Source> x;size_t s0=0;};
  std::vector<std::optional<TapRecipe>> tap_recipes{5};
  std::vector<TConvRuns> tcr{5};
  std::vector<std::optional<Source>> split_src{5};
  std::vector<size_t> split_st=std::vector<size_t>(5,0);
  static size_t row_bytes(int64_t rows,int64_t channels){auto result=window_inputs::rows_bytes(rows,channels);assert(result);return *result;}
  struct PhaseRecipe {std::array<program_stream::Required<window_stream::TapRows>,4> windows;Entry merge;int64_t blocks;};
  struct PhaseDx {Source dy,dy2;};
  std::vector<std::optional<PhaseRecipe>> phase_recipes{5};
  struct Pool3Term {int t,dy,dx;};
  struct PoolRecipe {program_stream::Required<window_stream::TapRows> select;int64_t selections;std::vector<program_stream::Required<window_stream::TapRows>> sums;Entry merge;};
  struct Rows {int64_t rs;};
  std::vector<std::optional<PoolRecipe>> pool_recipes{5};
  std::vector<std::optional<Rows>> pidx_rows{5};
  std::vector<PhaseDx> pdx{5};
  struct UpsampleRecipe {std::optional<program_stream::Required<window_stream::TapRows>> window;program_stream::Required<window_stream::Split> split;int64_t blocks;};
  std::vector<std::optional<UpsampleRecipe>> upsample_recipes{5};
  std::vector<std::optional<program_stream::Required<window_stream::Split>>> transposed_splits{5};
  std::vector<std::optional<program_stream::Required<WindowStream>>> transposed_phases{5};
  std::vector<Source> up_dy{5};
  std::vector<int64_t> xbw=std::vector<int64_t>(5,128),up_xrs=std::vector<int64_t>(5,0);
  std::vector<std::vector<size_t>> up_pre{5},sk{5};
  std::vector<size_t> pre_stream=std::vector<size_t>(5,0);
  std::vector<int64_t> cdy=std::vector<int64_t>(5,128);
  std::vector<Entry> stream;
  struct CoefTarget {int stage=-1;int slot=0;};
  struct Stage {const Handler* handler=nullptr;backward_inputs::Plan input_plan;};
  size_t n_st=5;
  std::vector<Stage> S{5};
  std::vector<Node> nodes=std::vector<Node>(5,Node{{{2,128,16,16}}});
  std::vector<int64_t> cin{128,128,128,256,128};
  std::vector<int64_t> cout{128,128,128,128,128},cw{128,128,128,128,128};
  std::vector<bool> bias=std::vector<bool>(5,false),k1=bias,k4=bias,stats=bias;
  struct PoolShape {int k=2,s=2;};
  std::vector<PoolShape> psh{5};
  Grid g,gup,gh,gf,gfull;
  std::vector<std::vector<Entry>> geometry_streams{5};
  std::vector<bool> tc=std::vector<bool>(5,false);
  std::vector<bool> s2{true,true,true,false,false},pool{false,false,false,true,true},mx{false,false,false,false,true};
  std::vector<std::variant<std::monostate,SplitRows,PhaseRows>> auxiliary=std::vector<std::variant<std::monostate,SplitRows,PhaseRows>>(5);
  std::vector<int> pidx=std::vector<int>(5,-1);
  std::vector<Entry> pstream;
  std::vector<std::vector<Entry>> prerequisite_runs{5};
  std::vector<std::vector<CoefTarget>> coef{5};
  std::vector<std::vector<CoefficientWindow>> coefficient_plans{5};
  const Node& node(size_t k)const{return nodes.at(k);}
  const Tensor& planned_tensor(gradient_source::Read read)const{assert(read.operand==0);return nodes.at(size_t(read.reader)).input;}
  coefficient_layout::Plan matrix(size_t,int64_t blocks,int64_t chunks,int64_t){return coefficient_layout::matrix(blocks,chunks,2,10);}
  coefficient_layout::Plan identity(size_t,int64_t blocks,int64_t,int64_t slot){return coefficient_layout::identity(blocks,slot);}
''' + coefficient + prerequisites + forward + backward + phases + up + pools + r'''
};
int main(){
  auto& compiler_catalogue=program_stream::catalogue();
SETUP
  compiler_catalogue.validate();
  Exec e;e.auxiliary[2]=e.describe_split_rows(2);e.nodes[3].input.shape={1,256,32,32};
  e.auxiliary[0]=Exec::PhaseRows{e.g,324,1024,1024,e.shared_producer<Exec::PhaseRows>(0)};
  e.auxiliary[1]=Exec::PhaseRows{e.g,324,1024,1024,e.shared_producer<Exec::PhaseRows>(1)};
  e.prerequisite_streams();
  assert(e.pstream.size()==2 && e.pidx==std::vector<int>({0,0,-1,1,-1}));
  assert(e.prerequisite_runs[0].size()==1 && e.prerequisite_runs[1].empty() && e.prerequisite_runs[2].empty());
  assert(e.prerequisite_runs[3].size()==1 && e.prerequisite_runs[4].empty());
  assert(e.prerequisite_runs[0][0].key==e.pstream[0].key && e.prerequisite_runs[3][0].key==e.pstream[1].key);
  assert(std::get<Exec::PhaseRows>(e.auxiliary[1]).producer==0);
  e.prerequisite_streams();assert(e.prerequisite_runs[0].size()==1 && e.prerequisite_runs[3].size()==1);
  Exec roots;roots.auxiliary[0]=Exec::PhaseRows{roots.g,324,1024,1024,roots.shared_producer<Exec::PhaseRows>(0)};
  roots.nodes[1].input.identity=1;assert(roots.shared_producer<Exec::PhaseRows>(1)==1);
  roots.auxiliary[1]=Exec::PhaseRows{roots.g,324,1024,1024,roots.shared_producer<Exec::PhaseRows>(1)};
  roots.nodes[2].input=roots.nodes[1].input;assert(roots.shared_producer<Exec::PhaseRows>(2)==1);
  assert(roots.shared_producer<Exec::SplitRows>(2)==2);
  const auto& phase=e.pstream[0].descriptor;const auto& pool=e.pstream[1].descriptor;
  assert(phase.phase==16 && phase.groups==2 && phase.wp==18 && phase.chunks==2 && phase.in_cin==128 && phase.out_rs==0);
  assert(pool.pool==32 && pool.groups==1 && pool.wp==34 && pool.chunks==2 && pool.in_cin==128);
  // Multi-block phase output keeps the existing explicit full row stride.
  Exec wide;wide.auxiliary[2]=wide.describe_split_rows(2);wide.cin[0]=256;wide.nodes[0].input.shape[1]=256;
  wide.nodes[1].input.identity=1;
  wide.auxiliary[0]=Exec::PhaseRows{wide.g,324,1024,1024,wide.shared_producer<Exec::PhaseRows>(0)};
  wide.auxiliary[1]=Exec::PhaseRows{wide.g,324,1024,1024,wide.shared_producer<Exec::PhaseRows>(1)};
  wide.prerequisite_streams();
  assert(wide.prerequisite_runs[0].size()==2 && wide.prerequisite_runs[1].size()==1);
  assert(wide.pstream[0].descriptor.out_rs==1024 && wide.pidx[0]!=wide.pidx[1]);
  Handler matrix{&Exec::matrix},identity{&Exec::identity},missing;
  e.S[1].handler=&matrix;e.S[2].handler=&identity;
  e.coef[0]={{1,0}};e.coef[1]={{2,1}};e.cin[1]=256;
  e.declare_coefficient_layouts();
  assert(e.coefficient_plans[0].size()==1 && e.coefficient_plans[1].size()==1 && e.coefficient_plans[2].empty());
  const auto& a=e.coefficient_plans[0][0];const auto& b=e.coefficient_plans[1][0];
  assert(a.descriptor.groups==1 && a.descriptor.wp==18 && a.descriptor.coef==2 && a.descriptor.chunks==2);
  assert(a.descriptor.coef_slot==10 && a.layout.object_stride==10 && a.layout.writes.size()==2);
  assert(b.descriptor.coef_slot==b.layout.object_stride && b.layout.writes.size()==2);
  assert(b.layout.writes[0].object_offset==1 && b.layout.writes[1].object_offset==1);
  // The shared typed store has no source/buffer fields. Both families can
  // declare exact descriptors before preparation allocates those resources.
  for(int64_t c:{64,128,256})for(bool bias:{false,true})for(bool k1:{false,true})for(bool split:{false,true}){
    Exec q;q.cin[0]=q.cout[0]=c;q.bias[0]=bias;q.k1[0]=k1;q.k4[0]=!k1;
    if(split)q.auxiliary[0]=q.describe_split_rows(0);
    q.declare_conv_geometry_streams(0);assert(q.geometry_streams[0].size()==1);
    const auto& s=q.geometry_streams[0][0].descriptor;const auto chunks=c/64;
    assert(s.chunks==(k1?chunks:4*chunks)+int(bias) && s.prologue==(split?(k1?2:30):0));
    assert(s.kernel==(k1?0:4) && s.narrow==(c==64));
    assert(s.classes==std::vector<int64_t>({0,chunks+int(bias),k1?0:chunks,k1?0:chunks,k1?0:chunks}));
    if(!bias)assert(s.in_cin==4*c && s.srcs.empty());
    else assert(s.srcs.size()==size_t(k1?2:3) && s.srcs[0]==std::make_pair(chunks,4*c));
    Exec no_phase;no_phase.s2[0]=false;no_phase.declare_conv_geometry_streams(0);assert(no_phase.geometry_streams[0].empty());
  }
  for(int64_t input:{64,128})for(int64_t output:{64,128,256})for(bool bias:{false,true}) {
    Exec q;q.tc[0]=true;q.s2[0]=false;q.cin[0]=input;q.cout[0]=output;q.bias[0]=bias;
    q.declare_conv_geometry_streams(0);
    assert(q.tap_recipes[0] && q.geometry_streams[0].size()==1 && !q.tcr[0].x && q.stream.empty());
    assert(q.tap_recipes[0]->needs.capabilities==std::set<std::string>({"window/engine/conv","window/fragment/prologue"}));
    const auto merge=q.geometry_streams[0][0].descriptor;
    assert(merge.merge==16 && merge.groups==2 && merge.wp==18 && merge.chunks==Grid::bw(output)/64);
    q.tcr[0].x=Exec::Source{{7},input};
    q.cin[0]=512;q.cout[0]=512;q.g.wp=38;q.gup.wp=10;
    q.streams_tconv(0);
    assert(q.tcr[0].s0==0 && q.stream.size()==5*size_t(Grid::blocks(output)));
    for(size_t block=0;block<size_t(Grid::blocks(output));++block) {
      for(size_t phase=0;phase<4;++phase) {
        const auto& descriptor=q.stream[5*block+phase].descriptor;
        assert(descriptor.wp==18 && descriptor.groups==(output==64?4:2) && descriptor.narrow==(output==64));
        assert(descriptor.chunks==input/64+int(bias) && descriptor.prologue==16 && descriptor.kernel==(bias?4:0));
        assert(descriptor.classes==std::vector<int64_t>({int(bias),0,0,0,input/64}));
        if(bias)assert((descriptor.srcs==std::vector<std::pair<int64_t,int64_t>>{{1,64},{input/64,input}}));
        else assert(descriptor.in_cin==input && descriptor.srcs.empty());
      }
      assert(q.stream[5*block+4].key==merge.key());
    }
  }
  for(int64_t input:{64,128,256})for(int64_t output:{64,128,256})for(int kernel:{3,4})for(bool shortcut:{false,true}) {
    if(kernel==4 && shortcut)continue;
    Exec q;q.cdy[0]=input;q.cw[0]=output;q.nodes[1].input.shape[1]=64;
    gradient_source::PhaseDx selected{gradient_source::dx_operands(0),std::nullopt,kernel};
    if(shortcut)selected.shortcut=gradient_source::dx_operands(1);
    q.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Identity{
      backward_inputs::Merged{gradient_source::Merged{selected}},true,0}};
    q.declare_phase_recipe(0);
    assert(q.phase_recipes[0] && q.stream.empty() && q.pdx[0].dy.at.empty());
    for(const auto& window:q.phase_recipes[0]->windows)
      assert(window.needs.capabilities==std::set<std::string>({"window/engine/conv","window/fragment/prologue"}));
    const size_t blocks=input>128?2:1;
    q.pdx[0].dy=Exec::Source{std::vector<int>(blocks,7),input>128?128:input};
    if(shortcut)q.pdx[0].dy2=Exec::Source{{9},64};
    q.cdy[0]=q.cw[0]=512;q.g.wp=38;q.gh.wp=10;q.nodes[1].input.shape[1]=256;
    q.emit_phase_windows(0);assert(q.pre_stream[0]==0 && q.stream.size()==5*size_t(Grid::blocks(output)));
    for(size_t block=0;block<size_t(Grid::blocks(output));++block) {
      for(size_t phase=0;phase<4;++phase) {
        const auto& descriptor=q.stream[5*block+phase].descriptor;
        const int cls=kernel==4?4:int(phase)+1;
        const int64_t chunks=input/64+int(shortcut && phase==0);
        std::vector<int64_t> classes(5,0);classes[size_t(cls)]=chunks;
        assert(descriptor.groups==(output==64?4:2) && descriptor.wp==18 && descriptor.narrow==(output==64));
        assert(descriptor.chunks==chunks && descriptor.classes==classes && descriptor.prologue==(int64_t(1)<<cls) && descriptor.kernel==0);
        if(blocks==1 && !(shortcut && phase==0))assert(descriptor.in_cin==input && descriptor.srcs.empty());
        else{
          std::vector<std::pair<int64_t,int64_t>> sources(blocks,{input/int64_t(blocks)/64,input>128?128:input});
          if(shortcut && phase==0)sources.emplace_back(1,64);
          assert(descriptor.in_cin==0 && descriptor.srcs==sources);
        }
      }
      const auto& merged=q.stream[5*block+4].descriptor;
      assert(merged.merge==16 && merged.wp==18 && merged.chunks==Grid::bw(output)/64);
    }
  }
  for(int64_t output:{64,128,256})for(int64_t input:{64,256})for(bool computed:{false,true}) {
    Exec q;q.cw[0]=output;q.cdy[0]=input;q.xbw[0]=Grid::bw(output);
    gradient_source::UpsampleSplit selected{gradient_source::Read{0,0}};
    if(computed)selected.source=gradient_source::dx_operands(0);
    q.S[0].input_plan.recipe=backward_inputs::Upsample{selected};
    q.declare_source_prerequisites(0);q.declare_upsample_geometry_streams(0);
    assert(q.upsample_recipes[0] && bool(q.upsample_recipes[0]->window)==computed && q.stream.empty());
    assert(q.upsample_recipes[0]->split.needs.capabilities==std::set<std::string>{"window/engine/copy"});
    bool missing_stride=false;try{q.emit_split(q.upsample_recipes[0]->split,0);}catch(const std::runtime_error&){missing_stride=true;}assert(missing_stride && q.stream.empty());
    const int64_t stride=computed?Grid::bw(output):256;
    q.up_xrs[0]=stride;
    if(computed){
      const size_t count=input>128?2:1;q.up_dy[0]=Exec::Source{std::vector<int>(count,7),input>128?128:input};
      assert(q.upsample_recipes[0]->window->needs.capabilities==std::set<std::string>({"window/engine/conv","window/fragment/prologue"}));
    }
    const auto sum=q.geometry_streams[0][0];
    q.cw[0]=q.cdy[0]=q.xbw[0]=512;q.gf.wp=38;q.gf.H=32;
    q.lower_upsample(0);
    const size_t per=computed?3:2,blocks=size_t(Grid::blocks(output));assert(q.stream.size()==per*blocks);
    for(size_t block=0;block<blocks;++block){
      const size_t offset=per*block;assert(q.up_pre[0][block]==offset && q.sk[0][block]==offset+per-1);
      if(computed){
        const auto& matrix=q.stream[offset].descriptor;
        assert(matrix.wp==18 && matrix.groups==(output==64?4:2) && matrix.chunks==input/64 && matrix.prologue==1 && matrix.classes.empty());
        if(input<=128)assert(matrix.in_cin==input && matrix.srcs.empty());
        else assert((matrix.srcs==std::vector<std::pair<int64_t,int64_t>>{{2,128},{2,128}}));
      }
      const auto& split=q.stream[offset+per-2].descriptor;
      assert(split.wp==18 && split.groups==2 && split.split==16 && split.chunks==Grid::bw(output)/64 && split.in_cin==stride);
      assert(q.stream[offset+per-1].key==sum.key);
    }
  }
  for(int64_t input:{64,128,256}){
    Exec q;q.cdy[0]=input;q.S[0].input_plan.recipe=backward_inputs::TransposedSplit{gradient_source::dx_operands(0)};
    q.declare_source_prerequisites(0);assert(q.transposed_splits[0] && !q.upsample_recipes[0] && q.stream.empty());
    q.cdy[0]=512;q.gf.wp=38;q.gf.H=32;
    q.emit_split(*q.transposed_splits[0],Grid::bw(input));const auto& split=q.stream.at(0).descriptor;
    assert(split.wp==18 && split.split==16 && split.chunks==Grid::bw(input)/64 && split.in_cin==Grid::bw(input));
  }
  // A dW reading the dY's phases: the phase run over dY's full grid instead of
  // the split; rerunning metadata on a split recipe drops it again.
  for(int64_t input:{64,128}){
    Exec q;q.cdy[0]=input;q.S[0].input_plan.recipe=backward_inputs::TransposedSplit{gradient_source::dx_operands(0),true};
    q.declare_source_prerequisites(0);
    assert(!q.transposed_splits[0] && q.transposed_phases[0] && q.stream.empty());
    const auto& d=q.transposed_phases[0]->recipe;
    assert(d.phase==q.gf.H && d.wp==q.gf.wp && d.groups==q.gf.B && d.chunks==Grid::bw(input)/64 &&
           d.in_cin==Grid::bw(input) && d.out_rs==0 && d.split==0);
    q.S[0].input_plan.recipe=backward_inputs::TransposedSplit{gradient_source::dx_operands(0)};
    q.declare_source_prerequisites(0);assert(q.transposed_splits[0] && !q.transposed_phases[0]);
  }
  for(int64_t width:{64,128,256})for(int kernel:{2,3}) {
    Exec q;q.cw[0]=width;
    const gradient_source::PoolDx pool{{0,0},{0,1},{0,2},kernel};
    q.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Identity{
      backward_inputs::Merged{gradient_source::Merged{pool}},true,0}};
    q.declare_pool_recipe(0);
    assert(q.pool_recipes[0] && !q.pidx_rows[0] && q.pdx[0].dy.at.empty() && q.stream.empty());
    assert(q.pool_recipes[0]->select.needs.capabilities==std::set<std::string>({
      "window/engine/conv","window/fragment/prologue","window/fragment/epilogue"}));
    assert(q.pool_recipes[0]->selections==(kernel==3?9:4) && q.pool_recipes[0]->sums.size()==size_t(kernel==3?3:0));
    bool missing_indices=false;try{q.emit_pool_windows(0);}catch(const std::bad_optional_access&){missing_indices=true;}assert(missing_indices && q.stream.empty());
    q.pdx[0].dy=Exec::Source{{7},Grid::bw(width)};q.pidx_rows[0]=Exec::Rows{2*Grid::bw(width)};
    q.cw[0]=512;q.g.wp=38;q.gh.wp=10;
    q.emit_pool_windows(0);assert(q.pre_stream[0]==0 && q.stream.size()==size_t(kernel==3?13:5));
    const size_t count=kernel==3?9:4;const int64_t chunks=Grid::bw(width)/64;
    for(size_t index=0;index<count;++index){
      const auto& select=q.stream[index].descriptor;
      assert(select.groups==(width==64?4:2) && select.wp==18 && select.chunks==chunks);
      assert(select.in_cin==Grid::bw(width) && select.srcs.empty() && select.prologue==2 && select.narrow==(width==64));
      assert(select.classes==std::vector<int64_t>({0,chunks,0,0,0}) && select.epilogue==2*Grid::bw(width) && select.epi_dot==0);
    }
    if(kernel==3)for(size_t phase=0;phase<3;++phase){
      const auto& sum=q.stream[count+phase].descriptor;const size_t terms=phase==2?4:2;
      assert(sum.groups==(width==64?4:2) && sum.wp==18 && sum.chunks==int64_t(terms)*chunks && sum.prologue==2 && sum.epilogue==0);
      assert(sum.classes==std::vector<int64_t>({0,int64_t(terms)*chunks,0,0,0}));
      assert((sum.srcs==std::vector<std::pair<int64_t,int64_t>>(terms,{chunks,Grid::bw(width)})));
      assert(q.pool_recipes[0]->sums[phase].needs.capabilities==std::set<std::string>({"window/engine/conv","window/fragment/prologue"}));
    }
    const auto& merge=q.stream.back().descriptor;assert(merge.merge==16 && merge.wp==18 && merge.chunks==chunks);
  }
  for(int64_t channels:{64,128,256,512})for(int64_t stride:{128,512}) {
    Exec q;q.cin[0]=channels;q.nodes[0].input.shape={3,channels,32,32};q.gfull.wp=34;
    q.auxiliary[0]=q.describe_split_rows(0);
    const auto& declared=std::get<Exec::SplitRows>(q.auxiliary[0]);
    assert(declared.bytes==size_t(324*4*channels*2) && !q.split_src[0] && q.stream.empty());
    assert(declared.split.needs.capabilities==std::set<std::string>{"window/engine/copy"});
    q.split_src[0]=Exec::Source{{7},stride};
    q.cin[0]=1024;q.nodes[0].input.shape={7,1024,64,64};q.gfull.wp=66;
    q.emit_split(0);assert(q.split_st[0]==0 && q.stream.size()==size_t(Grid::blocks(channels)));
    for(const auto& entry:q.stream){const auto& split=entry.descriptor;
      assert(split.groups==3 && split.wp==34 && split.chunks==Grid::bw(channels)/64 && split.split==32);
      assert(split.in_cin==stride && split.out_rs==(channels>128?4*channels:0));
    }
    // A later reader of the exact same Tensor shares producer0, without
    // allocating/admitting its source or emitting another split.
    q.nodes[1].input=q.nodes[0].input;q.cin[1]=q.cin[0];
    q.auxiliary[1]=q.describe_split_rows(1);
    assert(std::get<Exec::SplitRows>(q.auxiliary[1]).producer==0 && !q.split_src[1]);
    const size_t before=q.stream.size();q.emit_split(1);assert(q.stream.size()==before);
    // Equal shape/storage-like metadata alone must not merge Tensor identities.
    q.nodes[2].input=q.nodes[1].input;q.nodes[2].input.identity=2;
    q.auxiliary[2]=q.describe_split_rows(2);assert(std::get<Exec::SplitRows>(q.auxiliary[2]).producer==2);
    q.nodes[3].input=q.nodes[2].input;q.auxiliary[3]=q.describe_split_rows(3);
    assert(std::get<Exec::SplitRows>(q.auxiliary[3]).producer==2);
    q.nodes[4].input=q.nodes[1].input;q.auxiliary[4]=q.describe_split_rows(4);
    assert(std::get<Exec::SplitRows>(q.auxiliary[4]).producer==0);
  }
  bool invalid_output=false;try{window_stream::Split split{1,18,1,16,-1};}
  catch(const std::runtime_error&){invalid_output=true;}assert(invalid_output);
  for(int64_t c:{64,128,256})for(const auto mode:{std::pair<int,int>{2,2},{3,2},{3,1}}){
    Exec q;q.cin[0]=c;q.mx[0]=true;q.psh[0]={mode.first,mode.second};q.declare_max_geometry_streams(0);
    const auto& s=q.geometry_streams[0].at(0).descriptor;
    assert(s.max && s.groups==2 && s.wp==18 && s.out_rs==(c>64?2*c:0));
    assert(s.kernel==(mode.first==2 && mode.second==2?2:0));
    if(mode.second==2)assert(s.chunks==4 && s.prologue==30 && s.srcs.size()==4 && s.srcs[0].second==4*c);
    else assert(s.chunks==1 && s.prologue==1 && s.in_cin==Grid::bw(c));
  }
  for(int64_t c:{64,128,256}){
    Exec q;q.cw[0]=c;q.declare_bn_geometry_streams(0);assert(q.geometry_streams[0].size()==2);
    const auto& coefficient=q.geometry_streams[0][0].descriptor;const auto& sum=q.geometry_streams[0][1].descriptor;
    assert(coefficient.coef_bwd && coefficient.coef==Grid::bw(c)/64 && coefficient.groups==1 && coefficient.wp==18);
    assert(sum.add==2 && sum.chunks==Grid::bw(c)/64 && sum.prologue==1);
    q.geometry_streams[0].clear();q.declare_upsample_geometry_streams(0);
    const auto& up=q.geometry_streams[0].at(0).descriptor;const auto n=4*Grid::bw(c)/64;
    assert(up.chunks==n && up.prologue==2 && up.narrow==(c==64));
    assert(up.srcs.size()==1 && up.srcs[0]==std::make_pair(n,4*Grid::bw(c)));
    assert(up.classes==std::vector<int64_t>({0,n,0,0,0}));
  }
  e.S[1].handler=&missing;bool rejected=false;
  try{e.declare_coefficient_layouts();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
}
'''.replace('SETUP', catalogue_setup(catalogue(), 'compiler_catalogue'))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "geometry_streams.cpp", Path(folder) / "geometry_streams"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
