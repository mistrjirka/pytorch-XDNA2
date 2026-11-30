"""Raw producer tile admission must not confuse sum planes with wide tiles."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


class ChannelLayoutInputTest(unittest.TestCase):
    def test_actual_resolver_preserves_chunk_interfaces(self):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/chain_executor.inc').read_text()
        start=native.index('  void resolve_layout_inputs() {')
        resolver=native[start:native.index('  void declare_layout_output(',start)]
        start=native.index('  void declare_copy_sources(')
        sources=native[start:native.index('  void plan_row_handoffs(',start)]
        start=native.index('  static row_declarations::Reference previous_reference(')
        predecessors=native[start:native.index('  void declare_scalar_reads(',start)]
        start=native.index('  struct SavedRowsPlan {')
        previous_type=native[start:native.index('  std::vector<std::optional<SavedRowsPlan>>',start)]
        source=r'''
#include "row_declarations.h"
#include "window_stream.h"
#include "row_initialization.h"
#include "row_input_projection.h"
#include <cassert>
#include <memory>
#define TORCH_CHECK(condition,message) do { if(!(condition)) throw std::runtime_error(message); } while(false)
namespace at { struct Tensor { int64_t channels=0,stride=0; }; }
using RowWriteVersion=int;
struct PublishedWriteVersion {};
struct BoundaryWriteVersion {};
struct PublishedRows { bool zero_channels=false; };
struct PublishedValue { std::shared_ptr<PublishedRows> rows=std::make_shared<PublishedRows>(); };
std::shared_ptr<PublishedValue> virtual_value_of(const at::Tensor&) { return std::make_shared<PublishedValue>(); }
row_initialization::Copy initialized_copy() {
  channel_writes::Initialization value;value.value.assignments.resize(1);
  value.value.assignments.back().channels=3;
  return {std::move(value),row_initialization::DirectCompatibility{}};
}
struct Exec;
struct Handler { window_stream::Normal(Exec::*describe_normal_recipe)(size_t)=nullptr;
                 float(Exec::*coefficient_activation)(size_t)=nullptr; };
struct Grid {
  int64_t wp=18,m_total=324,read_rows=324;
  static int64_t pad(int64_t c){return window_inputs::padded_channels(c);}
  static int64_t blocks(int64_t c){return pad(c)>128?pad(c)/128:1;}
  static int64_t bw(int64_t c){return std::min<int64_t>(128,pad(c));}
  int64_t conv_groups(int64_t)const{return 2;}
  at::Tensor rows_tensor(int,int64_t c,int64_t stride,bool)const{return {c,stride};}
};
struct DeferredNode {};
struct ReadyRowSource {row_input_projection::Boundary parent;step_graph::Tensor view;};
std::optional<ReadyRowSource> ready_source;
std::optional<ReadyRowSource> describe_ready_row_source(const Grid&,
    const std::vector<std::shared_ptr<DeferredNode>>&,size_t,const step_graph::Read&){return ready_source;}
struct Exec {
  struct LayoutAttachment {size_t producer;};
  struct ConstantLayoutTile {int64_t block;};
  struct LayoutPass {
    std::variant<ConstantLayoutTile,row_initialization::CopyPass> value;
    program_stream::Required<window_stream::Materialize> work;
    std::optional<window_stream::Descriptor> descriptor;
  };
  struct LayoutRaster {
    int64_t block;bool preserve;std::vector<row_initialization::CopyTile> bands;
  };
  struct LayoutMaterialize {
    std::vector<LayoutPass> passes;
    std::vector<LayoutRaster> rasters;
    std::optional<window_inputs::OutputBuffer> temporary;
  };
  using LayoutInput=std::variant<LayoutAttachment,LayoutMaterialize>;
  struct Part {int up=1;};
  struct Parts {std::vector<Part> inputs;};
  struct Stage {
    std::optional<row_initialization::Initialization> row_init;
    int src=-1;const Handler* handler=nullptr;std::optional<Parts> parts;size_t node=0;
    std::array<std::optional<row_input_projection::Declaration>,2> input_projections;
  };
  struct UnboundProjection {};
  using CopySource=std::variant<UnboundProjection,forward_row_values::Value,row_declarations::ChannelProjection,ReadyRowSource>;
  std::vector<std::shared_ptr<DeferredNode>> order;
  std::vector<CopySource>copy_sources=std::vector<CopySource>(2);
  std::vector<std::optional<forward_row_values::Value>>row_values=std::vector<std::optional<forward_row_values::Value>>(2);
  const step_graph::Dataflow* provenance=nullptr;
  size_t n_st=2;Grid g;
  std::vector<Stage>S=std::vector<Stage>(2);
  std::vector<int64_t>cin_r{64,3},cout_r{3,4},cout{64,64};
  std::vector<bool>stats{false,false},s2{false,false},tc{false,false},k4{false,false};
  std::vector<std::optional<LayoutInput>>layout_inputs=std::vector<std::optional<LayoutInput>>(2);
  std::vector<std::vector<std::pair<size_t,size_t>>>exports=std::vector<std::vector<std::pair<size_t,size_t>>>(2);
  std::vector<window_stream::Exports>export_recipes=std::vector<window_stream::Exports>(2);
''' + previous_type + r'''
  std::vector<std::optional<SavedRowsPlan>> layout_previous_plans=std::vector<std::optional<SavedRowsPlan>>(2);
  using LayoutVersion=std::variant<std::shared_ptr<RowWriteVersion>,PublishedWriteVersion,BoundaryWriteVersion>;
  std::vector<int>out{0,1};std::vector<LayoutVersion>layout_versions=std::vector<LayoutVersion>(2);
  at::Tensor published;bool whole_publication=false,boundary_publication=false;
  int node(size_t k)const{return int(k);}
  void stage_node_results(int,std::vector<at::Tensor> values){published=values.at(0);whole_publication=true;}
  template<class Version>void stage_channel_copy(int,size_t,at::Tensor value,const row_initialization::CopyWrite&,Version){
    published=value;boundary_publication=std::is_same_v<Version,BoundaryWriteVersion>;
  }
  window_stream::Exports unary_exports(size_t k){window_stream::Exports r;r.count=1;r.channel_layout=true;return r;}
  window_stream::Normal conv(size_t){return window_stream::Convolution{2,g.wp,64,cout[0]==64,false,true,stats[0]};}
  window_stream::Normal sum(size_t){return window_stream::Sum{1,g.wp,std::min<int64_t>(128,Grid::pad(cout_r[0]))};}
''' + resolver + sources + predecessors + r'''
};
int main(){
 auto& c=program_stream::catalogue();
 SETUP
 c.validate();
 Handler conv{&Exec::conv},sum{&Exec::sum},opaque;
 for(bool written:{false,true})for(size_t role:{size_t(0),size_t(1)})for(bool remote:{false,true}) {
  step_graph::Tensor view{11,{1,3,16,16},{768,256,16,1},0,"BFloat16",true,false};
  step_graph::Dataflow flow;flow.writes.resize(3);
  if(written)flow.writes[0].push_back({view,step_graph::Argument{0,{}}});
  else flow.writes[0].push_back({view,step_graph::Output{role}});
  const step_graph::Read read{view,{0,{}},size_t(0)};
  auto rows=window_inputs::output_rows(18,324,128,51200,102400);assert(rows);
  forward_row_values::Value value{0,*rows,1,forward_row_values::Identity{},written?0:role};
  for(int failure=-1;failure<6;++failure) {
   Exec e;e.provenance=&flow;e.S[0].node=remote?9:0;e.S[1].node=1;e.S[1].row_init=initialized_copy();
   auto& copy=std::get<row_initialization::Copy>(*e.S[1].row_init);
   copy.source=row_initialization::SnapshotRequired{};copy.write.value.assignments.back().source=read;
   e.row_values[0]=value;
   row_declarations::Declaration declaration{view,value};
   if(failure==1)declaration.value.transform=forward_row_values::Coefficients{0};
   if(failure==2)copy.write.value.assignments.back().source.view.offset=1;
   if(failure==3){e.S[0].node=1;e.S[1].node=0;e.S[0].row_init=e.S[1].row_init;e.S[1].row_init.reset();}
   if(failure==4 && !remote)e.row_values[0].reset();
   if(failure==5)copy.source=row_initialization::DirectCompatibility{};
   row_declarations::Table table;
   if(failure!=0) {
    if(written)table.declare_written(flow,0,declaration);
    else table.declare({0,role},declaration);
   }
   e.declare_copy_sources(table);
   const size_t consumer=failure==3?0:1;
   const bool rejected=failure==0 || failure==1 || failure==2 || failure==3 || (failure==4 && !remote);
   assert(std::holds_alternative<Exec::UnboundProjection>(e.copy_sources[consumer])==rejected);
   if(rejected)continue;
   if(remote) {
    const auto& saved=std::get<row_declarations::ChannelProjection>(e.copy_sources[1]);
    assert(row_declarations::writer_node(saved.source)==0 && saved.read.producer==0);
    assert(std::holds_alternative<row_declarations::Written>(saved.source)==written);
    if(!written)assert(std::get<row_declarations::Output>(saved.source).index==role);
   } else {
    const auto& local=std::get<forward_row_values::Value>(e.copy_sources[1]);
    assert(local.producer==0 && local.output==(written?0:role) && local.rows.row_stride==128);
   }
  }
 }
 for(bool written:{false,true})for(size_t role:{size_t(0),size_t(1)})for(int failure=-1;failure<5;++failure) {
  Exec e;e.S[1].row_init=initialized_copy();
  auto& copy=std::get<row_initialization::Copy>(*e.S[1].row_init).write;
  const step_graph::Tensor view{11,{1,3,16,16},{768,256,16,1},0,"BFloat16",true,false};
  copy.value.view=view;
  copy.preserved().basis=written ? row_initialization::CopyPredecessor{channel_writes::WriteBasis{0,{view,{0,{}},std::nullopt}}}
                     : row_initialization::CopyPredecessor{0,view,step_graph::Output{role}};
  copy.preserved().root=written ? row_initialization::CopyRoot{row_initialization::WrittenRoot{0}}
                    : row_initialization::CopyRoot{row_initialization::OutputRoot{0,role}};
  auto rows=window_inputs::output_rows(18,324,128,51200,102400);assert(rows);
  row_declarations::Declaration value{view,{0,*rows,1,forward_row_values::Identity{},written?0:role}};
  if(failure==1)value.value.transform=forward_row_values::Coefficients{0};
  if(failure==2)copy.value.view.offset=1;
  if(failure==3)copy.preserved().basis.node=1;
  if(failure==4)value.value.rows.row_stride=32;
  step_graph::Dataflow flow;flow.writes.resize(1);flow.writes[0].push_back({view,step_graph::Argument{0,{}}});
  row_declarations::Table table;
  if(failure!=0) {
   if(written)table.declare_written(flow,0,value);
   else table.declare({0,role},value);
  }
  e.declare_previous_rows(table);
  assert(bool(e.layout_previous_plans[1])==(failure<0));
  if(failure<0) {
   const auto& previous=*e.layout_previous_plans[1];assert(previous.physical_channels==128);
   assert(std::holds_alternative<row_declarations::Written>(previous.source)==written);
   if(!written)assert(std::get<row_declarations::Output>(previous.source).index==role);
  }
 }
 for(int failure=-1;failure<2;++failure) {
  Exec e;e.S[1].row_init=initialized_copy();e.S[1].node=1;
  auto& copy=std::get<row_initialization::Copy>(*e.S[1].row_init);
  copy.source=row_initialization::SnapshotRequired{};
  const step_graph::Tensor view{11,{1,3,16,16},{768,256,16,1},0,"BFloat16",true,false};
  copy.write.value.assignments.back().source={view,{0,{}},std::nullopt};
  const auto identity=std::make_shared<const allocation_version::Identity>();
  ready_source=ReadyRowSource{{{1,0},{identity,0},64},view};
  if(failure==0)ready_source.reset();
  if(failure==1)ready_source->view.sizes[1]=4;
  row_declarations::Table table;e.declare_copy_sources(table);
  assert(std::holds_alternative<Exec::UnboundProjection>(e.copy_sources[1])==(failure>=0));
  if(failure<0) {
   const auto& ready=std::get<ReadyRowSource>(e.copy_sources[1]);
   assert(ready.parent.source.node==1 && ready.parent.physical_channels==64);
  }
 }
 for(int64_t channels:{4,129})for(int failure=-1;failure<2;++failure) {
  Exec e;e.S[1].node=1;
  const step_graph::Tensor parent{11,{1,channels,16,16},{channels*256,256,16,1},0,"BFloat16",true,false};
  auto part=parent;part.sizes[1]=3;
  auto source=part;source.sid=12;source.strides[0]=768;
  channel_writes::Assignment assignment{1,{source,{0,{}},std::nullopt},part,0,3};
  e.S[1].row_init=row_initialization::Copy{row_initialization::CopyWrite{{part,{1,{}},std::nullopt},parent,
      assignment,{{0,{}},{1,{}}}},row_initialization::DirectCompatibility{}};
  const auto identity=std::make_shared<const allocation_version::Identity>();
  ready_source=ReadyRowSource{{{1,1},{identity,0},Grid::pad(channels)},parent};
  if(failure==0)ready_source.reset();
  if(failure==1)ready_source->view.sizes[1]++;
  e.declare_previous_rows(row_declarations::Table{});
  assert(bool(e.layout_previous_plans[1])==(failure<0));
  if(failure<0) {
   const auto& plan=*e.layout_previous_plans[1];
   const auto& boundary=std::get<row_input_projection::Boundary>(plan.source);
   assert(boundary.source.node==1 && boundary.source.argument==1 && boundary.version.matches(identity,0));
   assert(std::holds_alternative<row_declarations::Boundary>(plan.reference()) && plan.physical_channels==Grid::pad(channels));
   e.cout_r[1]=channels;e.cout[1]=std::max<int64_t>(128,Grid::pad(channels));
   e.layout_versions[1]=BoundaryWriteVersion{};
  }
 }
 ready_source.reset();
 for(const Handler* handler:{&conv,&sum,&opaque})for(int64_t wp:{18,66,98})for(int64_t source:{3,35,65,128,129,195,512})for(int64_t target:{64,128,129,256,512}){
  if(target<source)continue;
  Exec e;e.g.wp=wp;e.S[0].handler=handler;e.S[1].row_init=initialized_copy();e.S[1].src=0;
  e.cout_r[0]=source;e.cin_r[1]=source;e.cout_r[1]=target;e.cout[0]=Grid::pad(source);
  std::get<row_initialization::Copy>(*e.S[1].row_init).write.value.assignments.back().channels=source;
  const bool fits=handler!=&opaque && Grid::blocks(e.cout[0])==1 && target<=e.cout[0] && (handler!=&sum || (source<=64 && wp<=66));
  e.resolve_layout_inputs();assert(e.layout_inputs[1]);
  assert(std::holds_alternative<Exec::LayoutAttachment>(*e.layout_inputs[1])==fits);
  if(fits){
   assert(std::get<Exec::LayoutAttachment>(*e.layout_inputs[1]).producer==0);
   assert(e.exports[0].size()==1 && e.export_recipes[0].count==2 && e.export_recipes[0].channel_layout);
   assert(e.cout[1]==e.cout[0]);
  }else{
   assert(e.exports[0].empty() && e.cout[1]==std::max<int64_t>(128,Grid::pad(target)));
   // Copy initialization materializes through per-block rasters (not passes):
   // one raster per 128-channel block of the target, bands partition the
   // [0,source) copy overlap, preserve is false, no copy temporary.
   const auto& materialize=std::get<Exec::LayoutMaterialize>(*e.layout_inputs[1]);
   assert(materialize.passes.empty());
   assert(!materialize.temporary.has_value());
   const size_t expect_blocks=size_t((target-1)/128+1);
   assert(materialize.rasters.size()==expect_blocks);
   for (size_t b=0;b<expect_blocks;++b) {
     const auto& raster=materialize.rasters[b];
     assert(raster.block==int64_t(b) && !raster.preserve);
     const int64_t lo=std::max<int64_t>(0,int64_t(b)*128);
     const int64_t hi=std::min<int64_t>(source,int64_t(b)*128+128);
     size_t channels=0;
     for (const auto& band:raster.bands) channels+=size_t(band.channels);
     assert(channels==size_t(std::max<int64_t>(0,hi-lo)));
     if (hi>lo) assert(!raster.bands.empty());
   }
  }

 }
 for(bool attached:{false,true}) {
  Exec e;e.S[0].handler=&conv;e.S[1].src=attached?0:-1;
  const step_graph::Tensor view{12,{2,3,16,16},{768,256,16,1},0,"BFloat16",true,false};
  auto input=view;input.sid=13;
  channel_writes::Assignment assignment{1,{input,{0,{}},std::nullopt},view,0,3};
  e.S[1].row_init=row_initialization::Copy{row_initialization::CopyWrite{{view,{1,{}},std::nullopt},assignment,{{0,{}},{1,{}}}},
      row_initialization::DirectCompatibility{}};
  e.cout_r[0]=e.cin_r[1]=e.cout_r[1]=3;
  e.resolve_layout_inputs();
  assert(std::holds_alternative<Exec::LayoutAttachment>(*e.layout_inputs[1])==attached);
  e.declare_previous_rows(row_declarations::Table{});assert(!e.layout_previous_plans[1]);
 }
 for (int64_t channels : {1,3,65,128,129,512}) {
  Exec e;e.S[0].handler=&conv;e.S[1].src=0;
  e.S[1].row_init=row_initialization::Constant{};
  e.cin_r[1]=channels;e.cout_r[1]=channels;
  e.resolve_layout_inputs();
  assert(e.exports[0].empty() && e.cout[1]==std::max<int64_t>(128,Grid::pad(channels)));
  const auto& fill=std::get<Exec::LayoutMaterialize>(*e.layout_inputs[1]);
  assert(fill.passes.size()==size_t(Grid::blocks(channels)));
  for(const auto& pass:fill.passes) {
    assert(pass.work.recipe.exports.count==1 && pass.work.recipe.chunks==Grid::pad(std::min<int64_t>(128,channels))/64);
    assert(pass.work.needs.capabilities.count("window/fragment/channel_layout"));
  }
 }
 {
  Exec e;e.S[0].handler=&conv;e.S[1].src=0;e.S[1].row_init=initialized_copy();
  e.cout_r[0]=e.cin_r[1]=195;e.cout[0]=256;e.cout_r[1]=512;
  auto& assignment=std::get<row_initialization::Copy>(*e.S[1].row_init).write.value.assignments.back();
  assignment.first=63;assignment.channels=195;
  e.resolve_layout_inputs();
  // Copy initialization materializes through rasters, not passes.
  // Copy initialization materializes through per-block rasters (not passes):
  // one raster per 128-channel destination block, bands partition the
  // [63,63+195) copy overlap, preserve is false (FromZero basis), and the
  // copy temporary is absent (CopyPass outputs never enter LayoutPass).
  const auto& materialize=std::get<Exec::LayoutMaterialize>(*e.layout_inputs[1]);
  assert(materialize.passes.empty());
  assert(!materialize.temporary.has_value());
  assert(materialize.rasters.size()==4);
  const int64_t blocks[4]={0,1,2,3};
  const size_t bands[4]={1,2,1,0};
  for (size_t i=0;i<4;++i) {
    assert(materialize.rasters[i].block==blocks[i]);
    assert(!materialize.rasters[i].preserve);
    assert(materialize.rasters[i].bands.size()==bands[i]);
  }
  const auto& b0=materialize.rasters[0].bands[0];
  assert(b0.source_block==0 && b0.source_first==0 && b0.destination_first==63 && b0.channels==65);
  const auto& b1a=materialize.rasters[1].bands[0];
  assert(b1a.source_block==0 && b1a.source_first==65 && b1a.destination_first==0 && b1a.channels==63);
  const auto& b1b=materialize.rasters[1].bands[1];
  assert(b1b.source_block==1 && b1b.source_first==0 && b1b.destination_first==63 && b1b.channels==65);
  const auto& b2=materialize.rasters[2].bands[0];
  assert(b2.source_block==1 && b2.source_first==65 && b2.destination_first==0 && b2.channels==2);
 }
 for(int reason=0;reason<7;++reason){
  Exec e;e.S[0].handler=&conv;e.S[1].row_init=initialized_copy();e.S[1].src=0;
  if(reason==0)e.S[1].src=-1;
  if(reason==1)e.stats[0]=true;
  if(reason==2)e.s2[0]=true;
  if(reason==3)e.S[0].parts=Exec::Parts{{{1},{1}}};
  if(reason==4)e.S[0].parts=Exec::Parts{{{2}}};
  if(reason==5) {
    auto& assignments=std::get<row_initialization::Copy>(*e.S[1].row_init).write.value.assignments;
    assignments.push_back(assignments.back());
  }
  if(reason==6)e.S[1].input_projections[0]=row_input_projection::ExternalRead{step_graph::Read{}};
  e.resolve_layout_inputs();assert(std::holds_alternative<Exec::LayoutMaterialize>(*e.layout_inputs[1]));
 }
}
'''.replace('SETUP',catalogue_setup(catalogue()))
        with tempfile.TemporaryDirectory() as folder:
            cpp,binary=Path(folder)/'layout.cc',Path(folder)/'layout'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-I'+str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
