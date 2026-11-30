"""Actual narrow pool dX plans/lowering/binding and independent wide scatter."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import sys
import json
import ast
import math
import shlex
from dataclasses import dataclass
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from row_copy import RowCopy
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


def actual_compiler_schedule():
 # Execute the real pure stream_schedule recorder, including ALL compiler
 # assertions and shim-tap emission. Only IRON data types/tap containers are
 # replaced; there is no native build, IR compilation or device access.
 from window_taps import TAPS,TAPS4,R4,tap_table
 from engine_catalogue import select_window_program,window_stream_requirements
 from window_program import FRAGMENTS,program_keeps
 class Template:
  def __class_getitem__(cls,value):return value
 class Tap:
  def __init__(self,shape,offset,sizes,strides):
   self.shape=shape;self.offset=offset;self.sizes=sizes;self.strides=strides
   assert offset>=0 and all(n>0 for n in sizes) and all(n>=0 for n in strides)
   assert offset+sum((n-1)*stride for n,stride in zip(sizes,strides))<math.prod(shape)
 class Tiler:
  @staticmethod
  def group_tiler(shape,tile,groups):
   assert shape==tile and groups==(1,1)
   return [Tap(shape,0,[1,1,*shape],[0,0,shape[1],1])]
 scope=dict(__name__=__name__,dataclass=dataclass,TAPS=TAPS,TAPS4=TAPS4,R4=R4,tap_table=tap_table,
   select_window_program=select_window_program,window_stream_requirements=window_stream_requirements,
   FRAGMENTS=FRAGMENTS,program_keeps=program_keeps,np=SimpleNamespace(ndarray=Template,dtype=Template),
   bfloat16=object(),v8bfp16ebs8=object(),TensorAccessPattern=Tap,TensorTiler2D=Tiler,Tile=lambda c,r:(c,r))
 tree=ast.parse((ROOT/'xdna_train/_designs/conv3x3w.py').read_text())
 start=next(n.lineno for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Tuple) and
   any(isinstance(x,ast.Name) and x.id=='COLS' for x in t.elts) for t in n.targets))
 end=next(n.lineno for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MERGE_COLS' for t in n.targets))
 names={'StreamSchedule','ScheduleOp','_Tasks','ScheduleRecorder','CoreWrites','chain_fill','chain_drain','stream_schedule','phase_plan','pool_plan'}
 selected=[n for n in tree.body if isinstance(n,(ast.Assign,ast.Assert)) and start<=n.lineno<=end or
           isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
 exec(compile(ast.Module(body=selected,type_ignores=[]),'actual_compiler_stream_schedule','exec'),scope)
 return scope['stream_schedule']


class TiledPoolBackwardPlanTest(unittest.TestCase):
 def test_actual_shared_select_packet_keeps_geometry_identity_and_equal_phase_control(self):
  text=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  a=text.index('std::shared_ptr<Conv3x3wPacked> pool_select_packet(');packet=text[a:text.index('template <class Execution,',a)]
  code=r'''
#include <cassert>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include <bit>
#include <cstdint>
#include "chain_packet_cache.h"
constexpr size_t kObj=9216;
struct R{static constexpr int64_t kKStep=64;};
struct Grid {int64_t wp=34,H=2,m_total=136;static int64_t bw(int64_t c){return c<=64?64:128;}};
enum class XdnaAct{None,Relu};
struct XdnaAffine {struct Values {std::vector<float>scale,bias;};Values values;explicit XdnaAffine(Values v):values(std::move(v)){};};
struct XdnaLazySegment {std::shared_ptr<XdnaAffine>affine;XdnaAct act=XdnaAct::None;float slope=0.f;};
struct Conv3x3wPacked {std::vector<uint8_t>data;void*ptr;explicit Conv3x3wPacked(size_t n):data(n,0xd5),ptr(data.data()){};};
auto acquire_packed(size_t n){return std::make_shared<Conv3x3wPacked>(n);}
const std::vector<uint8_t>&identity_objects(int64_t c){static std::vector<uint8_t>one(kObj,0x91),two(2*kObj,0xa2);return c==64?one:two;}
int syncs=0;struct ExecBase {static void sync(const std::shared_ptr<Conv3x3wPacked>&){++syncs;}};
struct Call {int64_t channel,total,wp,h,rows;bool select;float bias;};std::vector<Call>calls;
void write_prologue_object(uint8_t*dst,const XdnaLazySegment*segment,int64_t channel,int64_t total,int64_t wp,int64_t h,int64_t rows,int){
 std::memset(dst,0x33,64);const bool select=segment && segment->affine;
 if(select){assert(segment->act==XdnaAct::Relu);assert(segment->affine->values.scale.at(size_t(channel))==1.f);}
 calls.push_back({channel,total,wp,h,rows,select,select?segment->affine->values.bias.at(size_t(channel)):0.f});
}
// The refactor moved packet assembly behind chain_packet_cache: the probe
// includes that real header and mirrors only its torch-bound glue.
struct PacketSource {bool operator==(const PacketSource&)const=default;};
using PacketKey=chain_packet_cache::Key;
using PacketFields=chain_packet_cache::Fields<PacketSource>;
using PacketSignature=PacketFields::Signature;
using PacketCache=chain_packet_cache::Cache<Conv3x3wPacked,PacketSource>;
using PacketUpdate=chain_packet_cache::Update<PacketSource>;
PacketCache&chain_packets(){static auto*cache=new PacketCache(size_t(384)<<20);return *cache;}
std::pair<const float*,const float*>affine_data(const XdnaLazySegment&seg){
 if(!seg.affine)return{nullptr,nullptr};return{seg.affine->values.scale.data(),seg.affine->values.bias.data()};}
PacketKey prologue_key(const Grid&g){PacketKey key;key.add(g.wp,g.H,g.m_total);return key;}
void append_prologue(PacketKey&key,const XdnaLazySegment*seg,int64_t channels){
 key.add(channels,seg?seg->act:XdnaAct::None,seg?std::bit_cast<uint32_t>(seg->slope):0u,seg&&bool(seg->affine));
 if(seg&&seg->affine){const auto[scale,shift]=affine_data(*seg);
  for(int64_t i=0;i<channels;++i)key.add(std::bit_cast<uint32_t>(scale[size_t(i)]),std::bit_cast<uint32_t>(shift[size_t(i)]));}}
PacketCache::Packet chain_packet(const char*kind,const void*,PacketKey key,size_t bytes,
                                 const std::shared_ptr<Conv3x3wPacked>&view={}){
 if(view){key.add(bytes);return chain_packets().device(std::move(key),view);}
 return chain_packets().owned(kind,0,std::move(key),bytes,acquire_packed);}
struct PacketBuild {
 PacketCache::Packet packet;PacketUpdate update;std::shared_ptr<Conv3x3wPacked>bb;uint8_t*bytes;
 PacketBuild(const char*kind,const void*anchor,PacketKey key,size_t size,
             const std::shared_ptr<Conv3x3wPacked>&view={}):
     packet(chain_packet(kind,anchor,std::move(key),size,view)),update(packet.entry->fields),
     bb(packet.buffer),bytes(static_cast<uint8_t*>(bb->ptr)){}
 void finish(){update.finish([&]{ExecBase::sync(bb);});}
};
''' +packet+r'''
int main(){Grid half;
 for(int64_t channels:{64,128,256})for(int64_t block=0;block<(channels+127)/128;++block)for(int phase=0;phase<4;++phase){
  calls.clear();syncs=0;const int64_t chunks=Grid::bw(channels)/64;
  auto packet=pool_select_packet(half,channels,channels,channels,block,phase,{});
  assert(packet->data.size()==size_t(2*chunks+1)*kObj && calls.size()==size_t(2*chunks) && syncs==1);
  for(int64_t chunk=0;chunk<chunks;++chunk){
   const auto&input=calls[size_t(chunk)];const auto&mask=calls[size_t(chunks+chunk)];
   assert(input.channel==(block*chunks+chunk)*64 && input.total==channels && !input.select);
   assert(mask.channel==input.channel && mask.total==channels && mask.select && mask.bias==-float(phase));
   assert(input.wp==34 && input.h==2 && input.rows==136 && mask.wp==34 && mask.h==2 && mask.rows==136);
   const auto&identity=identity_objects(Grid::bw(channels));
   assert(std::memcmp(packet->data.data()+size_t(2*chunk+1)*kObj,identity.data()+size_t(chunk)*kObj,kObj)==0);
   int32_t equal=0;std::memcpy(&equal,packet->data.data()+size_t(2*chunks)*kObj+size_t(chunk)*4096+3072+24,4);assert(equal==1);
  }
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'packet.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++20','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
       '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

 def test_actual_planner_distinguishes_cold_registered_and_retained_indices(self):
  text=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
  a=text.index('bool whole(const Tensor* t)');whole=text[a:text.index('// A channel slice',a)]
  a=text.index('bool pool_bwd_ok(const Node& n)');ordinary=text[a:text.index('// A parameter',a)]
  a=text.index('    } else if(check=="max_pool_backward") {');a=text.index('\n',a)+1
  branch=text[a:text.index('    } else if (check == "batch_norm")',a)]
  code=r'''
#include "step_graph.h"
#include "max_pool_stripe_plan.h"
#include <cassert>
#include <map>
#include <array>
using namespace step_graph;
const Tensor*T(const Node&n,size_t a){return a<n.args.size() && n.args[a].kind==Value::Tensor_?&n.args[a].t:nullptr;}
double num(const Value&v){return v.kind==Value::Bool?double(v.b):v.num;}
bool ints_are(const Value&v,int64_t n){return v.kind==Value::Ints && v.ints==std::vector<int64_t>{n,n};}
''' +whole+r'''
bool single_block(int64_t c){return c>=1 && c<=128;}
bool grid_ok(const Tensor*t){return whole(t) && t->sizes[1]>0 && t->sizes[1]<=4096;}
bool half_grid_fits(int64_t w){return w%2==0 && w/2<=64;}
''' +ordinary+r'''
bool select(const Graph&graph,size_t i,bool future){
 const auto&n=graph[i];const auto dataflow=trace(graph);std::string why;
 struct Plan {std::map<size_t,int>tiled_pools;std::map<size_t,max_pool_plan::Operation>stripe_pools;
          std::map<size_t,std::array<Read,3>>tiled_pool_backwards;std::vector<std::string>placement; }p;
 p.placement.resize(graph.size());if(future)p.tiled_pools.emplace(0,0);
''' +branch+r'''
 return p.tiled_pool_backwards.count(i)!=0;
}
Value tensor(int64_t sid,std::vector<int64_t>shape,const char*dtype="BFloat16"){
 Value v;v.kind=Value::Tensor_;v.t.sid=sid;v.t.sizes=shape;v.t.dtype=dtype;v.t.strides.resize(shape.size());
 int64_t stride=1;for(size_t a=shape.size();a--;){v.t.strides[a]=stride;stride*=shape[a];}return v;
}
Node node(int64_t c,int64_t w){
 Node n;n.op="aten::max_pool2d_with_indices_backward.";
 n.args={tensor(4,{1,c,2,w/2}),tensor(1,{1,c,4,w})};
 for(int64_t a:{2,2,0,1}){Value v;v.kind=Value::Ints;v.ints={a,a};n.args.push_back(v);}
 Value ceil;ceil.kind=Value::Bool;n.args.push_back(ceil);n.args.push_back(tensor(2,{1,c,2,w/2},"Long"));
 n.out={tensor(5,{1,c,4,w}).t};return n;
}
int main(){
 for(int64_t c:{64,128}){
  auto wide=node(c,130);assert(!pool_bwd_ok(wide));
  assert(select({wide},0,false)); // ready retained index; runtime still checks typed owner
  Graph cold(3);cold[0].out={tensor(3,{1,c,2,65}).t,tensor(2,{1,c,2,65},"Long").t};
  cold[1].out={tensor(4,{1,c,2,65}).t};cold[2]=wide;
  assert(select(cold,2,true) && !select(cold,2,false)); // only the declared tiled producer
  auto ordinary=node(c,128);assert(pool_bwd_ok(ordinary) && !select({ordinary},0,false));
  auto bad=wide;bad.args[7].t.pending=true;assert(!select({bad},0,false));
  bad=wide;bad.args[7].t.dtype="BFloat16";assert(!select({bad},0,false));
  bad=wide;bad.args[7].t.offset=1;assert(!select({bad},0,false));
  bad=node(c,131);assert(!select({bad},0,false));
  bad=wide;bad.args[5].ints={2,2};assert(!select({bad},0,false));
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'admission.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
       '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

 def test_actual_geometry_lower_bind_and_global_scatter(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  source=(ROOT/'xdna_train/_native/tiled_pool_backward_execution.inc').read_text()
  a=chain.index('struct PhasePlan {');plans=chain[a:chain.index('// One chain\'s grid',a)]
  a=chain.index('struct Grid {');grid=chain[a:chain.index('  output_storage::Allocation',a)]
  a=chain.index('  window_inputs::RowStorage row_storage(');grid+=chain[a:chain.index('  // A stage\'s output buffer',a)]
  a=chain.index('  Target block(');grid+=chain[a:chain.index('  // The NPU rows',a)]+'};\n'
  a=native.index('int64_t conv_win_span(');span=native[a:native.index('\nstruct Conv3x3wStrips',a)]
  a=native.index('int64_t rows_alloc_groups(');allocate=native[a:native.index('\n',a)]
  a=chain.index('program_stream::Required<window_stream::TapRows> pool_select_recipe(')
  recipe=chain[a:chain.index('std::shared_ptr<Conv3x3wPacked> pool_select_packet',a)]
  a=chain.index('void add_stream(StreamList& list,');add=chain[a:chain.index('// DDR_PATCH',a)]
  a=source.index('  struct Tile {');tile=source[a:source.index('  std::vector<Tile>',a)]
  a=source.index('    if(!gradient_layout || !index_layout)return;');body=source[a:source.index('  bool prepare_data()',a)]
  a=source.index('  void lower() {');lower=source[a:source.index('  bool load_programs()',a)]
  a=source.index('  bool bind() {');bind=source[a:source.index('  void results()',a)]
  code=r'''
#include "row_copy.h"
#include "window_stream.h"
#include <cassert>
#include <iostream>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("bad grid");}while(false)
constexpr int64_t kSumGroupRows=4096,kConv3x3wMaxWidth=64,kConv3x3wWinRows=198;
constexpr uint64_t kRegion=uint64_t(1)<<28;
constexpr int kStride2Phases[4][2]={{0,0},{0,1},{1,0},{1,1}};
struct R {static constexpr int64_t kGroupOutRows=2048;static int64_t ceil_div(int64_t a,int64_t b){return (a+b-1)/b;}};
struct Conv3x3wPacked {void*bo=this;};
struct Target {void*bo;uint64_t off;};using Targets=std::map<int,std::vector<Target>>;
using WindowStream=window_stream::Descriptor;using StreamList=program_stream::StreamList;
struct SourceRegionOverflow:std::runtime_error{using std::runtime_error::runtime_error;};
''' +span+allocate+plans+grid+recipe+add+r'''
struct Rows {Conv3x3wPacked*npu;};struct Published {Rows rows;};struct IndexOwner {std::shared_ptr<Conv3x3wPacked>rows;};
struct Planner {
 Grid output_grid;int64_t channels;window_inputs::OutputBuffer output;
 std::optional<window_inputs::RowStorage>gradient_layout,index_layout;
 std::vector<program_stream::ScheduledKernel>program_stages;StreamList stream;std::vector<Targets>targets;
 std::optional<Published>gradient;std::shared_ptr<IndexOwner>index_owner;
 std::shared_ptr<Conv3x3wPacked>result=std::make_shared<Conv3x3wPacked>(),sums=result;
''' +tile+r'''
 std::vector<Tile>tiles;
 Planner(int64_t b,int64_t c,int64_t h,int64_t w):output_grid(b,h,w),channels(c),output(output_grid.output_plan(output_grid.conv_groups(c)*2048,c)){
  Grid small(b,h/2,w/2);gradient_layout=small.output_plan(small.conv_groups(c)*2048,c).rows;
  index_layout=small.output_plan(small.gs*4096,c).rows;
 }
 void plan(){
''' +body+lower+bind+r'''
};
int main(){auto&c=program_stream::catalogue();
''' +catalogue_setup(catalogue())+r'''
 // Exercise every even tail, including H2/C64 where a fixed 60-wide
 // work grid is not aligned. Emit REAL lower() descriptors for the compiler.
 std::set<std::string>emitted;
 for(int64_t batch:{1,2})for(int64_t channels:{64,128})for(int64_t height:{2,4,6})for(int64_t tail=2;tail<=64;tail+=2){
  Planner p(batch,channels,height,128+tail);p.plan();p.lower();
  for(const auto&t:p.tiles){
   assert(t.full.H==height && t.half.H==height/2 && t.full.W%8==0 && t.full.W<=64 && t.valid_width<=t.full.W);
   assert(batch*(height/2)*(t.full.W/2)*channels%256==0);
   for(const auto&r:t.gradient_copy.copies)assert(r.count==t.valid_width/2);
   for(const auto&r:t.index_copy.copies)assert(r.count==t.valid_width/2);
   for(const auto&r:t.stitch.copies)assert(r.count==t.valid_width);
  }
  for(size_t i=0;i<p.stream.size();++i){const auto&s=p.stream[i];const auto&t=p.tiles[i/8];
   if(s.family!="conv3x3w" || !emitted.insert(s.key).second)continue;
   const bool merge=i%8==6;
   const size_t source=merge?t.phase_bytes:t.input_plan.rows.bytes;
   const size_t target=merge?t.merged_plan.rows.bytes-t.full.margin(channels):t.phase_bytes-size_t(t.half.wp+1)*channels*2;
   std::cout<<"S {\"arguments\":"<<program_stream::quote_json(s.arguments)<<",\"regions\":"<<(merge?"true":"false")
    <<",\"caps\":{\"x\":"<<source<<",\"c\":"<<target<<",\"xe\":"<<t.input_plan.rows.bytes
    <<",\"b\":"<<size_t(2*channels/64+1)*9216<<",\"s\":"<<size_t(2048+64)*128*2<<"}}\n";
  }
 }
 for(int64_t batch:{1,2})for(int64_t channels:{64,128})for(int64_t width:{130,194}){
  Planner p(batch,channels,4,width);p.plan();p.lower();assert(p.stream.size()==8*p.tiles.size() && p.program_stages.size()==p.stream.size());
  Conv3x3wPacked gradient;p.gradient=Published{{&gradient}};p.index_owner=std::make_shared<IndexOwner>(IndexOwner{p.result});
  for(auto&t:p.tiles){t.gradient=p.result;t.index=p.result;t.merged=p.result;for(auto&phase:t.phases)phase=std::make_shared<Conv3x3wPacked>();for(auto&packet:t.packets)packet=p.result;}
  assert(p.bind() && p.targets.size()==p.stream.size());
  for(size_t i=0;i<p.tiles.size();++i){const auto&t=p.tiles[i];
   assert(t.half.W<=32 && t.select.recipe.matrix.wp<=34 && t.full.W<=64);
   for(int phase=0;phase<4;++phase){const auto&target=p.targets[8*i+2+phase];
    assert(target.at(0)[0].bo==t.gradient->bo && target.at(3)[0].bo==t.index->bo);
    assert(target.at(2)[0].bo==t.phases[size_t(phase)]->bo);
    assert(target.at(2)[0].off==uint64_t((phase/2*t.half.wp+phase%2)*channels*2));
   }
   assert(p.targets[8*i+6].at(0).size()==4);
   assert(p.targets[8*i+6].at(2)[0].off==t.full.margin(channels));
   for(size_t j=0;j<8;++j){const auto physical=c.compiler_key(p.stream[8*i+j]);assert(!physical.empty());}
   std::cout<<batch<<" "<<channels<<" "<<width<<" "<<p.gradient_layout->base<<" "<<p.index_layout->base<<" "<<p.output.rows.base<<" "
     <<t.first<<" "<<t.input_plan.rows.base<<" "<<t.half.wp<<" "<<t.merged_plan.rows.base<<" "<<t.full.wp<<" "
     <<t.gradient_copy.description()<<" "<<t.index_copy.description()<<" "<<t.stitch.description()<<"\n";
  }
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'backward.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
       '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)
  groups={};phase_bits=(0,0x3f80,0x4000,0x4040);compiler_descriptors=[]
  def transfer(plan,source,target):
   for a,d,width,count,step,ds in plan.parts[2]:
    for i in range(count):
     aa=(a+i*step)//2;dd=(d+i*ds)//2;target[dd:dd+width//2]=source[aa:aa+width//2]
  for line in ran.stdout.splitlines():
   if line.startswith('S '):compiler_descriptors.append(json.loads(line[2:]));continue
   *numbers,gc,ic,stitch=line.split();b,c,w,gbase,ibase,base,first,tbase,hwp,mbase,fwp=map(int,numbers)
   gc,ic,stitch=map(RowCopy,(gc,ic,stitch));key=(b,c,w)
   if key not in groups:
    dy=[0]*(gc.parts[0]//2);indices=[0]*(ic.parts[0]//2)
    for bb in range(b):
     for y in range(2):
      for x in range(w//2):
       for ch in range(c):
        dy[gbase+((bb*4+y)*(w//2+2)+x)*c+ch]=0x3e00+(bb+ch+y*3+x)%64
        indices[ibase+((bb*4+y)*(w//2+2)+x)*c+ch]=phase_bits[(bb+ch+2*y+x)%4]
    groups[key]=(dy,indices,[0]*(stitch.parts[1]//2),gbase,ibase,base)
   dy,indices,wide,_,_,_=groups[key];tg=[0]*(gc.parts[1]//2);ti=[0]*(ic.parts[1]//2)
   transfer(gc,dy,tg);transfer(ic,indices,ti);merged=[0]*(stitch.parts[0]//2)
   for bb in range(b):
    for y in range(2):
     for x in range(hwp-2):
      for ch in range(c):
       at=tbase+((bb*4+y)*hwp+x)*c+ch;phase=phase_bits.index(ti[at])
       merged[mbase+((bb*6+2*y+phase//2)*fwp+2*x+phase%2)*c+ch]=tg[at]
   transfer(stitch,merged,wide)
  for (b,c,w),(dy,indices,wide,gbase,ibase,base) in groups.items():
   expected=[0]*len(wide)
   for bb in range(b):
    for y in range(2):
     for x in range(w//2):
      for ch in range(c):
       phase=phase_bits.index(indices[ibase+((bb*4+y)*(w//2+2)+x)*c+ch])
       expected[base+((bb*6+2*y+phase//2)*(w+2)+2*x+phase%2)*c+ch]=dy[gbase+((bb*4+y)*(w//2+2)+x)*c+ch]
   self.assertEqual(wide,expected,(b,c,w))
  schedule=actual_compiler_schedule();self.assertEqual(len(compiler_descriptors),112)
  for descriptor in compiler_descriptors:
   arguments=descriptor['arguments'];words=shlex.split(arguments);options={}
   for i in range(0,len(words),2):
    name=words[i][2:].replace('-','_');value=words[i+1]
    options['maxp' if name=='max' else name]=value if name in ('classes','srcs') else int(value)
   emitted=schedule(**options,engines='conv+copy',program='prologue+epilogue')
   self.assertTrue(emitted.ops,(arguments,'no compiler shim transfers'))
   self.assertEqual(sum(op.kind=='group' for op in emitted.ops),sum(op.kind=='finish' for op in emitted.ops))
   # Check emitted shim reads/drains against actual native BO allocations,
   # including the phase target shift and merge's C margin relocation.
   for op in emitted.ops:
    frames=[]
    if op.kind in ('fill','drain'):
     if op.chain and op.chain.parts:frames.extend(op.chain.parts)
     elif op.chain and op.chain.taps:frames.extend((op._rt_data,tap) for tap in op.chain.taps)
     else:frames.append((op._rt_data,op.tap))
    for data,tap in frames:
     first=tap.offset;last=first+sum((n-1)*stride for n,stride in zip(tap.sizes,tap.strides))
     if descriptor['regions'] and data=='x':
      self.assertEqual(first//(1<<27),last//(1<<27));last%=1<<27
     self.assertLessEqual((last+1)*(9 if data=='b' else 2),descriptor['caps'][data],(arguments,data))
  # This is the actual old failing tail, rejected by the compiler guard,
  # not a copy of the modulo predicate embedded only in the test.
  with self.assertRaisesRegex(AssertionError,'phase size not a multiple'):
   schedule(groups=1,wp=4,chunks=1,merge=4,engines='conv+copy',program='prologue+epilogue')

if __name__=='__main__':unittest.main()
