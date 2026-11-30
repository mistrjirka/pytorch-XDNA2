"""Actual tiled-pool metadata preserves complete values/indices and scatter coordinates."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from row_copy import RowCopy
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


class TiledPoolPlanTest(unittest.TestCase):
 def test_actual_constructor_binds_namespace_contract_despite_inherited_member(self):
  native=(ROOT/'xdna_train/_native/tiled_pool_execution.inc').read_text()
  start=native.index('const ExecutorContract contract{');contract=native[start:native.index('\nstruct IndexOwner',start)]
  start=native.index('  Exec(size_t event,');constructor=native[start:native.index('  bool prepare_metadata()',start)]
  code=r'''
#include "step_graph.h"
#include "window_inputs.h"
#include <cassert>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
struct DeferredNode {};
struct ExecutorContract {const char*what;const char*metadata_label;const char*prepare_label;const char*submission_label;std::function<bool()>enabled;};
namespace tiled_pool_exec {
''' +contract+r'''
struct ExecBase {
 const std::vector<std::shared_ptr<DeferredNode>>& order;
 const size_t n_st;
 const ExecutorContract& contract; // Same inherited name as production.
 const std::shared_ptr<const step_graph::Dataflow> provenance;
 ExecBase(const std::vector<std::shared_ptr<DeferredNode>>& nodes,size_t stages,const ExecutorContract& spec,
          std::shared_ptr<const step_graph::Dataflow> flow):order(nodes),n_st(stages),contract(spec),provenance(std::move(flow)){
  // Check identity before invoking callbacks: an inherited uninitialized
  // reference must never become the executor's contract authority.
  assert(&spec==&tiled_pool_exec::contract);
  assert(contract.enabled() && std::string(contract.what)=="tiled pool");
 }
};
constexpr int64_t kSumGroupRows=4096;
struct Grid {
 int64_t B,H,W,gs=1,read_rows=4096,wp;
 Grid(int64_t b,int64_t h,int64_t w):B(b),H(h),W(w),wp(w+2){}
 window_inputs::RowStorage row_storage(int64_t,size_t,int64_t)const{return {};}
 window_inputs::OutputBuffer output_plan(int64_t count,int64_t channels)const{
  window_inputs::OutputBuffer result{};result.blocks=size_t(channels);result.written=size_t(count);return result;
 }
};
struct Exec:ExecBase {
 size_t node;step_graph::Read read;Grid output_grid;int64_t channels;window_inputs::OutputBuffer output;window_inputs::RowStorage index_layout;
''' +constructor+r'''
};
}
int main(){
 std::vector<std::shared_ptr<DeferredNode>>order{std::make_shared<DeferredNode>()};
 const auto flow=std::make_shared<const step_graph::Dataflow>();
 for(int64_t width:{128,130,194})for(int64_t channels:{64,128}){
  step_graph::Read read;read.view.sizes={2,channels,4,width};
  alignas(tiled_pool_exec::Exec) unsigned char storage[sizeof(tiled_pool_exec::Exec)];
  std::memset(storage,0,sizeof(storage));
  auto* execution=new(storage)tiled_pool_exec::Exec(7,read,order,flow);
  assert(&execution->contract==&tiled_pool_exec::contract && execution->contract.enabled());
  assert(execution->n_st==1 && execution->provenance==flow && &execution->order==&order);
  assert(execution->node==7 && execution->read.view.sizes==read.view.sizes);
  assert(execution->output_grid.B==2 && execution->output_grid.H==2 && execution->output_grid.W==width/2);
  assert(execution->channels==channels && execution->output.blocks==size_t(channels) && execution->output.written==4096);
  execution->~Exec();
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'constructor.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
      '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

 def test_actual_planner_prefers_stripe_for_zoo_resident_and_compact_inputs(self):
  planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
  start=planner.index('struct PoolShape {');helpers=planner[start:planner.index('// t as channels',start)]
  start=planner.index('bool whole(const Tensor* t)');whole=planner[start:planner.index('// A channel slice',start)]
  start=planner.index('bool single_block(int64_t c)');single=planner[start:planner.index('\n',start)]
  start=planner.index('      bool by_max = false;',planner.index('} else if (check == "max_pool")'))
  branch=planner[start:planner.index('    } else if(check=="max_pool_backward")',start)]
  code=r'''
#include "step_graph.h"
#include "max_pool_stripe_plan.h"
#include <cassert>
#include <map>
using namespace step_graph;
constexpr int64_t kConv3x3wMaxWidth=64;
const Tensor* T(const Node& n,size_t argument){return argument<n.args.size() && n.args[argument].kind==Value::Tensor_?&n.args[argument].t:nullptr;}
double num(const Value& value){return value.kind==Value::Bool?double(value.b):value.num;}
bool ints_are(const Value& value,int64_t want){return value.kind==Value::Ints && value.ints.size()==2 && value.ints[0]==want && value.ints[1]==want;}
''' +whole+single+helpers+r'''
enum class Kind {None,Pool};
struct Result {bool tiled;bool stripe;int placed;std::string why;int needs;};
Result select(const Node& n,bool place_ok=true,bool adaptive=false){
 const size_t i=0;std::vector<Node> g{n};
 if(adaptive){Node consumer;consumer.op="aten::_adaptive_avg_pool2d.";Value input;input.kind=Value::Tensor_;input.t=*n.out[0];consumer.args={input};g.push_back(consumer);}
 const auto dataflow=trace(g);std::string why;
 struct Plan {std::map<size_t,Read> tiled_pools;std::map<size_t,max_pool_plan::Operation> stripe_pools;
              std::vector<std::string>placement{1};}p;
 struct Stage {Kind kind=Kind::None;}st;
 struct Lowering {int needs=16;} lowering;const auto*low=&lowering;
 int placed=0,needs=0;
 auto grid_of=[](const Tensor&){return 0;};auto fragment_bit=[](const char*){return 8;};
 auto place=[&](Stage& stage,const char*,int,std::initializer_list<int>,int required){
  assert(stage.kind==Kind::Pool);++placed;needs=required;return place_ok?0:-1;
 };
''' +branch+r'''
 return {!p.tiled_pools.empty(),!p.stripe_pools.empty(),placed,why,needs};
}
Node node(int64_t channels,int64_t width){
 Node n;Value input;input.kind=Value::Tensor_;input.t.sizes={1,channels,4,width};
 input.t.strides={channels*4*width,4*width,width,1};input.t.dtype="BFloat16";
 n.args={input};
 for(int64_t value:{2,2,0,1}){Value v;v.kind=Value::Ints;v.ints={value,value};n.args.push_back(v);}
 Value ceil;ceil.kind=Value::Bool;ceil.b=false;n.args.push_back(ceil);
 auto output=input.t;output.sizes={1,channels,2,width/2};n.out={output};return n;
}
Node zoo_node(int64_t b,int64_t c,int64_t h,int64_t k,bool live_indices=true) {
 auto n=node(c,h);
 auto layout=[&](Tensor& t,int64_t w){t.sizes={b,c,w,w};t.strides={c*w*w,w*w,w,1};};
 auto& input=n.args[0].t;input.sid=17;layout(input,h);input.row_root_shape=input.sizes;
 n.args[1].ints={k,k};n.args[3].ints={k==3,k==3};
 auto& output=*n.out[0];output.sid=18;layout(output,h/2);
 auto index=output;index.sid=19;index.dtype="Long";
 n.out.push_back(live_indices?std::optional<Tensor>(index):std::nullopt);
 n.out_alias={-1,-1};return n;
}
int main(){
 for (const auto& s:std::vector<std::array<int64_t,4>>{{8,64,128,2},{8,128,64,2},{8,64,64,2},
        {8,256,32,2},{8,512,16,2},{8,512,8,2},{8,32,96,2},{8,64,96,2},{8,64,48,2},
        {32,64,32,3},{8,64,112,3},{40,64,64,2},{64,64,64,2}}){
  for(bool live:{false,true}){
   auto n=zoo_node(s[0],s[1],s[2],s[3],live);bool by_max=false;
   assert(pool_reason(n,&by_max).empty() && by_max);
   auto stripe=select(n);assert(stripe.stripe && !stripe.tiled && !stripe.placed && stripe.why.empty());
   n.args[0].t.row_root_shape.clear();
   auto nonresident=select(n);assert(nonresident.stripe && !nonresident.tiled && !nonresident.placed && nonresident.why.empty());
  }
 }
 for(int64_t c:{64,128}){
  const auto ordinary=node(c,128);bool max=false;
  assert(pool_reason(ordinary,&max).empty() && max);
  const auto old=select(ordinary);assert(!old.tiled && !old.stripe && !old.placed && old.why.find("split-max retired")!=std::string::npos);
  const auto rejected_place=select(ordinary,false);
  assert(!rejected_place.tiled && !rejected_place.placed && rejected_place.why==old.why);
  const auto wide=node(c,130);assert(pool_reason(wide)=="pool: width 130");
  const auto fallback=select(wide);assert(fallback.tiled && fallback.placed==0 && fallback.why.empty());
  auto invalid=wide;invalid.args[0].t.dtype="Float";
  assert(!select(invalid).tiled && select(invalid).placed==0);
  invalid=node(c,131);assert(!select(invalid).tiled && select(invalid).placed==0);
  invalid=wide;invalid.args[3].ints={1,1};assert(!select(invalid).tiled && select(invalid).placed==0);
 }
 const auto multiblock=select(node(256,128));assert(!multiblock.tiled && !multiblock.placed && multiblock.why.find("split-max retired")!=std::string::npos);
 assert(!select(node(256,130)).tiled);
 auto terminal=node(512,8);terminal.args[0].t.sid=1;terminal.out[0]->sid=2;
 assert(select(terminal,true,true).tiled);
 assert(!select(terminal).tiled);
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'admission.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
      '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

 def test_actual_rectangles_keep_seams_global_indices_and_backward_scatter(self):
  native=(ROOT/'xdna_train/_native/tiled_pool_execution.inc').read_text()
  start=native.index('  struct Tile {');tile=native[start:native.index('  std::vector<Tile>',start)]
  start=native.index('    if(!source_layout)return;');body=native[start:native.index('  static std::shared_ptr<Conv3x3wPacked>',start)]
  code=r'''
#include "row_copy.h"
#include "step_graph.h"
#include "window_stream.h"
#include <iostream>
#include <cassert>
struct Conv3x3wPacked {};
constexpr int64_t kSumGroupRows=4096;
struct Grid {
 int64_t B,H,W,wp,m_total,gs=1,read_rows=8192;
 Grid(int64_t b,int64_t h,int64_t w):B(b),H(h),W(w),wp(w+2),m_total(b*(h+2)*(w+2)){}
 window_inputs::RowStorage row_storage(int64_t c,size_t bytes,int64_t rs=0)const{
  const int64_t bw=std::min<int64_t>(c,128);
  return window_inputs::output_rows(wp,m_total,rs?rs:bw,(read_rows+wp+1)*bw,bytes).value();
 }
 window_inputs::OutputBuffer output_plan(int64_t written,int64_t c)const {
  const int64_t bw=std::min<int64_t>(c,128),blocks=(c+127)/128;
  const size_t bytes=size_t(read_rows+wp+1)*bw*2;
  return window_inputs::output_buffer(row_storage(c,bytes*blocks),blocks,bytes,size_t(wp+1)*bw*2,size_t(wp+1+written)*bw*2).value();
 }
};
struct PoolPlan {int64_t units=32;};PoolPlan pool_plan(int64_t,int64_t,int64_t){return {};}
struct Planner {
 step_graph::Read read;Grid output_grid;int64_t channels;
 window_inputs::OutputBuffer output;window_inputs::RowStorage index_layout;std::optional<window_inputs::RowStorage>source_layout;
 std::vector<program_stream::ScheduledKernel>program_stages;
''' +tile+r'''
 std::vector<Tile>tiles;
 Planner(int64_t b,int64_t c,int64_t h,int64_t w):output_grid(b,h/2,w/2),channels(c),output(output_grid.output_plan(4096,c)),index_layout(output_grid.row_storage(c,size_t(output_grid.read_rows+output_grid.wp+1)*c*2,c)){
  read.view.sizes={b,c,h,w};Grid input(b,h,w);source_layout=input.output_plan(4096,c).rows;
 }
 void plan(){
''' +body+r'''
};
int main(){auto& c=program_stream::catalogue();
''' +catalogue_setup(catalogue())+r'''
 {Planner p(8,512,8,8);p.plan();assert(p.tiles.size()==4 && p.program_stages.size()==16);
  for(const auto& t:p.tiles){assert(t.pool.in_cin==128 && t.pool.chunks==2);assert(!t.gather.description().empty() && !t.values.description().empty() && !t.indices.description().empty());}}
 for(int64_t batch:{1,2})for(int64_t channels:{64,128})for(int64_t width:{130,194}){
  Planner p(batch,channels,4,width);p.plan();assert(p.program_stages.size()==4*p.tiles.size());
  for(const auto&t:p.tiles)std::cout<<batch<<" "<<channels<<" "<<width<<" "<<p.source_layout->base<<" "<<p.output.rows.base<<" "
    <<t.first<<" "<<t.input_plan.rows.base<<" "<<t.input.wp<<" "<<t.raw_layout.base<<" "<<t.output.wp<<" "
    <<t.gather.description()<<" "<<t.values.description()<<" "<<t.indices.description()<<"\n";
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'pool.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
      '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)
  groups={}
  def transfer(plan,source,target):
   for a,d,width,count,step,ds in plan.parts[2]:
    for i in range(count):
     aa=(a+i*step)//2;dd=(d+i*ds)//2;target[dd:dd+width//2]=source[aa:aa+width//2]
  for line in ran.stdout.splitlines():
   *numbers,gather,value,index=line.split();b,c,w,sbase,base,first,ibase,iwp,rbase,owp=map(int,numbers)
   gather,value,index=map(RowCopy,(gather,value,index));key=(b,c,w)
   if key not in groups:
    source=[0]*(gather.parts[0]//2)
    for bb in range(b):
     for y in range(4):
      for x in range(w):
       for ch in range(c):source[sbase+((bb*6+y)*(w+2)+x)*c+ch]=(x*11+y*17+ch*3)%31
    for bb in range(b):
     for yy,xx,block in ((0,0,(23,23,7,11)),(0,64,(7,23,23,11)),(2,w-2,(7,11,23,23))):
      if xx+1>=w: continue
      for at,word in enumerate(block):
       for ch in range(c):source[sbase+((bb*6+yy+at//2)*(w+2)+xx+at%2)*c+ch]=word
    groups[key]=(source,[0]*(value.parts[1]//2),[0]*(index.parts[1]//2),base)
   source,values,indices,_=groups[key];tile=[0]*(gather.parts[1]//2);transfer(gather,source,tile)
   raw=[0]*(value.parts[0]//2);tw=iwp-2
   for bb in range(b):
    for y in range(2):
     for x in range(tw//2):
      for ch in range(c):
       samples=[tile[ibase+((bb*6+2*y+py)*iwp+2*x+px)*c+ch] for py in range(2) for px in range(2)]
       maximum=max(samples);t=samples.index(maximum);at=rbase+((bb*4+y)*owp+x)*2*c+ch
       raw[at]=maximum;raw[at+c]=t
   transfer(value,raw,values);transfer(index,raw,indices)
  for (b,c,w),(source,values,indices,base) in groups.items():
   scatter={};reference={}
   for bb in range(b):
    for y in range(2):
     for x in range(w//2):
      for ch in range(c):
       samples=[source[(w+3)*c+((bb*6+2*y+py)*(w+2)+2*x+px)*c+ch] for py in range(2) for px in range(2)]
       at=base+((bb*4+y)*(w//2+2)+x)*c+ch;t=indices[at]
       self.assertEqual(values[at],max(samples));self.assertEqual(t,samples.index(max(samples)))
       # The retained index rs=C,c0=0 is read by the existing backward selector.
       global_index=(2*y+t//2)*w+2*x+t%2
       expected=(2*y+samples.index(max(samples))//2)*w+2*x+samples.index(max(samples))%2
       scatter[bb,ch,global_index]=scatter.get((bb,ch,global_index),0)+1+x
       reference[bb,ch,expected]=reference.get((bb,ch,expected),0)+1+x
   self.assertEqual(scatter,reference)

if __name__=='__main__':unittest.main()
