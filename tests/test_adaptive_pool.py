"""Pure adaptive frame geometry, IEEE arithmetic, and cold catalogue contracts.
Run --torch-oracle with a CPU Torch interpreter/autoload disabled for ATen parity.
No xdna_train/backend or device imports.
"""
from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'xdna_train/_designs'),str(ROOT/'tests')]
TORCH_ORACLE='--torch-oracle' in sys.argv
if TORCH_ORACLE:sys.argv.remove('--torch-oracle')


def grid_source():
    chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
    native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
    a=chain.index('struct PhasePlan {');s=chain[a:chain.index('// One chain\'s grid',a)]
    a=chain.index('struct Grid {');s+=chain[a:chain.index('  output_storage::Allocation',a)]
    a=chain.index('  window_inputs::RowStorage row_storage(');s+=chain[a:chain.index('  // A stage\'s output buffer',a)]+'};\n'
    a=native.index('int64_t conv_win_span(');span=native[a:native.index('\nstruct Conv3x3wStrips',a)]
    a=native.index('int64_t rows_alloc_groups(');allocate=native[a:native.index('\n',a)]
    return span+allocate+s


class AdaptivePoolTest(unittest.TestCase):
    def build(self,code,shared=False):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        cpp=Path(temporary.name)/'probe.cpp';binary=cpp.with_suffix('.so' if shared else '')
        cpp.write_text(code)
        command=['c++','-std=c++17','-O2','-ffp-contract=off','-fno-fast-math',
                 '-I'+str(ROOT/'xdna_train/_native'),'-I'+str(ROOT/'xdna_train/_designs')]
        if shared:command+=['-shared','-fPIC']
        built=subprocess.run(command+[str(cpp),'-o',str(binary)],capture_output=True,text=True)
        self.assertEqual(built.returncode,0,built.stderr)
        return binary

    def test_ieee_fuzz_and_real_grid_rectangles(self):
        code=r'''
#include "adaptive_pool.h"
#include "float_loss_bits.h"
#include "adaptive_pool_bits.h"
#include "window_stream.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("Grid contract");}while(false)
constexpr int64_t kSumGroupRows=4096,kConv3x3wMaxWidth=64,kConv3x3wWinRows=198;
struct R {static constexpr int64_t kGroupOutRows=2048;static int64_t ceil_div(int64_t a,int64_t b){return (a+b-1)/b;}};
using WindowStream=window_stream::Descriptor;
struct SourceRegionOverflow:std::runtime_error{using std::runtime_error::runtime_error;};
''' +grid_source()+r'''
uint32_t bits(float x){uint32_t y;std::memcpy(&y,&x,4);return y;}
float value(uint32_t x){float y;std::memcpy(&y,&x,4);return y;}
uint16_t round_bf(float x){auto n=bits(x);if(std::isnan(x))return 0x7fc0;const uint32_t low=n&65535;
 return uint16_t((n>>16)+(low>32768 || (low==32768 && ((n>>16)&1))));}
float real(uint16_t x){return value(uint32_t(x)<<16);}
bool equal(uint32_t a,uint32_t b){return a==b || ((a&0x7fffffff)>0x7f800000 && (b&0x7fffffff)>0x7f800000);}
int main(){
 uint32_t seed=0xcafe1234;
 for(unsigned i=0;i<500000;++i){seed=seed*1664525+1013904223;const auto a=seed;seed=seed*1664525+1013904223;const auto b=seed;
  volatile float x=value(a),y=value(b);const float sum=x+y;
  assert(equal(adaptive_pool_bits::add(a,b),bits(sum)));
  const unsigned shift=i%7;const float scaled=x/float(1u<<shift);
  assert(equal(adaptive_pool_bits::divide_power2(a,shift),bits(scaled)));
 }
 for(uint32_t word=0;word<65536;++word)for(unsigned shift=0;shift<=6;++shift)
  assert(adaptive_pool_bits::divide(uint16_t(word),shift)==round_bf(real(uint16_t(word))/float(1u<<shift)));
 // The folded sweep keeps no host-side chunk bounds: shapes the old Plan
 // rejected (17x17 windows past the 64-term frame, 65 channels past the
 // 64-lane groups) now lower as ordinary sweep descriptors, while
 // non-positive extents still fail at construction.
 for(auto shape:std::vector<std::array<int64_t,4>>{{1,64,17,17},{1,65,4,4}}){
  adaptive_pool::SweepPlan sweep(shape,2,2,false);
  assert(sweep.source_shape()==shape);
  using Raster=adaptive_pool::SweepPlan::Raster;
  const auto stream=sweep.stream(Raster::nchw(sweep.source_shape()),Raster::nchw(sweep.output_shape()),true);
  assert(stream.key().size()>1 && stream.args().rfind("--sweep ",0)==0);}
 for(auto shape:std::vector<std::array<int64_t,4>>{{1,64,0,4},{1,0,4,4}}){bool rejected=false;
  try{adaptive_pool::SweepPlan sweep(shape,2,2,false);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
 std::cout<<"500000 IEEE pairs/scales, exhaustive BF16 power2 division + C64/128/512 B1/2 FWD/BWD sweep-worker mapping PASS\n";
}
'''
        binary=self.build(code)
        result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);print(result.stdout.strip())

    def test_actual_admission_and_lowered_submission_keys(self):
        native=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        a=native.index('    if (check == "adaptive_average")');admission=native[a:native.index('    if (check=="scalar_norm")',a)]
        a=native.index('const Tensor* T(');tensor_arg=native[a:native.index('bool ints_are(',a)]
        a=native.index('bool whole(');whole=native[a:native.index('// A channel slice',a)]
        execution=(ROOT/'xdna_train/_native/adaptive_pool_execution.inc').read_text()
        a=execution.index('  void lower() {');lower=execution[a:execution.index('  bool load_programs()',a)]
        from cpp_program_catalogue import catalogue_setup
        from program_catalogue import catalogue
        from adaptive_pool_sweep import AdaptiveSweep
        code=r'''
#include "adaptive_pool.h"
#include "step_graph.h"
#include "float_device_layout.h"
#include "window_stream.h"
#include <cassert>
#include <iostream>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("Grid contract");}while(false)
constexpr int64_t kSumGroupRows=4096,kConv3x3wMaxWidth=64,kConv3x3wWinRows=198;
struct R {static constexpr int64_t kGroupOutRows=2048;static int64_t ceil_div(int64_t a,int64_t b){return (a+b-1)/b;}};
using WindowStream=window_stream::Descriptor;
struct SourceRegionOverflow:std::runtime_error{using std::runtime_error::runtime_error;};
''' +grid_source()+r'''
using namespace step_graph;
''' +tensor_arg+whole+r'''
bool admitted(Node node){Graph g{node};auto dataflow=step_graph::trace(g);
 struct {std::map<size_t,adaptive_pool::SweepPlan>adaptive_pools;std::map<size_t,adaptive_pool::SweepPlan>adaptive_float_pools;std::vector<std::string>placement{1};}p;
 for(int i=0;i<1;++i){const auto&n=g[size_t(i)];const std::string check="adaptive_average";
''' +admission+r'''
 }return !p.adaptive_pools.empty();
}
Tensor tensor(int64_t c,int64_t h,int64_t w,int64_t sid){Tensor t;t.sid=sid;t.dtype="BFloat16";t.sizes={1,c,h,w};t.strides={c*h*w,h*w,w,1};return t;}
Node operation(bool back,int64_t c,int64_t ih,int64_t iw,int64_t oh,int64_t ow){
 Node n;n.op=back?"aten::_adaptive_avg_pool2d_backward.":"aten::_adaptive_avg_pool2d.";
 Value x;x.kind=Value::Tensor_;x.t=tensor(c,ih,iw,1);
 Value dy;dy.kind=Value::Tensor_;dy.t=tensor(c,oh,ow,2);
 Value size;size.kind=Value::Ints;size.ints={oh,ow};
 n.args=back?std::vector<Value>{dy,x}:std::vector<Value>{x,size};n.out={back?x.t:dy.t};n.out[0]->sid=3;return n;
}
struct Lower {std::optional<adaptive_pool::SweepPlan::Stream>sweep;program_stream::StreamList stream;
''' +lower+r'''
};
int main(){auto&c=program_stream::catalogue();
''' +catalogue_setup(catalogue())+r'''
 auto degenerate=operation(true,64,4,8,1,1);assert(admitted(degenerate));
 degenerate.args[0].t.strides={64,1,64,64};assert(!admitted(degenerate));
 for(bool back:{false,true})for(int64_t channels:{64,128,512}){
  auto n=operation(back,channels,4,4,7,7);assert(admitted(n));
  n.args[0].t.dtype="Float";assert(!admitted(n));
  assert(admitted(operation(back,channels,5,5,3,3)));
  assert(admitted(operation(back,channels,17,17,2,2)));
  assert(admitted(operation(back,channels+1,4,4,7,7)));
  adaptive_pool::SweepPlan p({1,channels,4,4},7,7,back);const auto in=p.source_shape(),out=p.output_shape();
  Grid sg(1,in[2],in[3]),dg(1,out[2],out[3]);
  using Raster=adaptive_pool::SweepPlan::Raster;
  Lower l; l.sweep=p.stream(Raster::rows(sg.output_plan(sg.conv_groups(channels)*2048,channels).rows,in),
                            Raster::rows(dg.output_plan(dg.conv_groups(channels)*2048,channels).rows,out),false);
  l.lower();assert(l.stream.size()==1);
  std::vector<program_stream::ScheduledKernel>declared;
  for(const auto&s:l.stream){declared.emplace_back(c.select(s).needs);
   std::cout<<program_stream::quote_json(c.compiler_key(s))<<" "<<program_stream::quote_json(s.family)<<" "<<program_stream::quote_json(s.arguments)<<"\n";}
  program_stream::validate_schedule(declared,l.stream,c);
 }
}
'''
        binary=self.build(code);result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        import shlex
        for line in result.stdout.splitlines():
            key,family,args=shlex.split(line)
            self.assertEqual(family,'adaptive_sweep')
            self.assertEqual(key,AdaptiveSweep(args.split()[1]).key)

    def test_vgg_folded_dense_dx_declares_the_adaptive_backward_input(self):
        dense=(ROOT/'xdna_train/_native/dense_linear_execution.inc').read_text()
        a=dense.index('  std::optional<chain_exec::Grid> folded_dx_grid()');decl=dense[a:dense.index('  bool prepare_metadata()',a)]
        code=r'''
#include "adaptive_pool.h"
#include "dense_linear.h"
#include "row_declarations.h"
#include "window_stream.h"
#include <cassert>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("Grid contract");}while(false)
struct R {static constexpr int64_t kGroupOutRows=2048;static int64_t ceil_div(int64_t a,int64_t b){return (a+b-1)/b;}};
constexpr int64_t kSumGroupRows=4096,kConv3x3wMaxWidth=64,kConv3x3wWinRows=198;
using WindowStream=window_stream::Descriptor;
''' +grid_source()+r'''
namespace chain_exec {using ::Grid;}
struct Observer {virtual void declare_values(row_declarations::Table&) const=0;};
struct Dense:Observer {dense_linear::Logical logical;size_t node=0;step_graph::Tensor out;
 Dense(dense_linear::Logical op,step_graph::Tensor value):logical(std::move(op)),out(std::move(value)){}
 std::optional<step_graph::Tensor> output_view(size_t,size_t)const{return out;}
''' +decl+r'''
};
int main(){
 using namespace step_graph;using namespace row_declarations;
 Tensor dy;dy.xdna=true;dy.dtype="BFloat16";dy.sid=1;dy.sizes={8,512,7,7};dy.strides={25088,49,7,1};
 Tensor dx=dy;dx.sid=2;dx.sizes={8,512,4,4};dx.strides={8192,16,4,1};
 Dense producer(dense_linear::Logical(dy.sizes,25088,4096,1,false,true),dy);
 Dataflow flow;flow.reads.resize(3);flow.writes.resize(3);
 flow.writes[0].push_back({dy,step_graph::Output{0}});
 flow.writes[1].push_back({dx,step_graph::Output{0}});
 flow.reads[1].push_back({dy,{0,{}},0});flow.reads[2].push_back({dx,{0,{}},1});
 Table table;
 table.accept_input(1,flow.reads[1][0].argument,Formats::Raster);
 table.accept_input(2,flow.reads[2][0].argument,Formats::Raster);
 table.resolve_consumers(flow);
 assert(table.accepted_output({1,0})==Formats::Raster);
 assert(!primary_rows(table,flow,flow.reads[1][0])); // old Dense V2 no-op declaration
 producer.declare_values(table);
 const auto* found=primary_rows(table,flow,flow.reads[1][0]);
 assert(found && found->value.blocks==4);
 const auto g=producer.folded_dx_grid();assert(g && row_copy::same(found->value.rows,producer.folded_dx_layout(*g)));
 adaptive_pool::SweepPlan p({8,512,4,4},7,7,true);
 Grid target(8,4,4);const auto rows=target.output_plan(target.groups*2048,512).rows;
 using Raster=adaptive_pool::SweepPlan::Raster;
 assert(!p.stream(Raster::rows(found->value.rows,p.source_shape()),Raster::rows(rows,p.output_shape()),false).descriptor.empty());
}
'''
        ran=subprocess.run([str(self.build(code))],capture_output=True,text=True,timeout=15)
        self.assertEqual(ran.returncode,0,ran.stderr)

    def test_installed_symint_fallback_schema_compiles_actual_wrapper(self):
        # Syntax-check only this typed wrapper against the installed ATen API.
        # No native extension build/link, backend import, or fallback execution.
        include=Path('/home/jirka/programovani/magistr/nis/.venv/lib/python3.12/site-packages/torch/include')
        if not (include/'ATen/native/CPUFallback.h').exists():self.skipTest('CPU Torch headers unavailable')
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        a=native.index('at::Tensor adaptive_average_xdna(')
        wrapper=native[a:native.index('at::Tensor adaptive_average_backward_xdna(',a)]
        code=r'''
#include <ATen/native/CPUFallback.h>
#include <ATen/ops/_adaptive_avg_pool2d.h>
#include <type_traits>
void xdna_cpu_fallback(const c10::OperatorHandle&,torch::jit::Stack*);
''' +wrapper+r'''
using Op=at::_ops::_adaptive_avg_pool2d;
using Sym=at::native::call_fallback_fn_symint<&xdna_cpu_fallback,Op>;
using Default=at::native::call_fallback_fn<&xdna_cpu_fallback,Op>;
static_assert(std::is_same_v<decltype(&adaptive_average_xdna),Op::schema*>);
static_assert(std::is_same_v<decltype(&Sym::call),Op::schema*>);
static_assert(!std::is_same_v<decltype(&Default::call),Op::schema*>);
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'symint.cpp';cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++20','-fsyntax-only','-I'+str(include),
                '-I'+str(include/'torch/csrc/api/include'),str(cpp)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)

    def test_actual_adapter_kernel_call_matches_byte_arena_and_keeps_bits(self):
        import numpy as np
        from types import SimpleNamespace,ModuleType
        from unittest.mock import patch
        from adaptive_pool import adaptive_pool_engine,CORE,INPUT_BYTES,CORE_OUTPUT_BYTES
        from stage_storage import plan_stage_storage
        # Execute the actual adapter/KernelSpec factory and its emit callback.
        # Only the external compiler and AIE arena operations are replaced.
        shared=ModuleType('shared_program')
        names=('name','variant','core','memory','persistent_bytes','parameter_words','input_depth','prepare')
        shared.ImageEngine=lambda *a:SimpleNamespace(**dict(zip(names,a)))
        shared.PreparedEngine=lambda kernels,bind:SimpleNamespace(kernels=kernels,bind=bind)
        iron=ModuleType('aie.iron');flow=ModuleType('aie.iron.controlflow');flow.range_=range
        calls=[]
        class Function:
            def __init__(self,name,**kw):self.types=kw['arg_types']
            def resolve(self):pass
            def __call__(self,*args):
                for declared,actual in zip(self.types,args):
                    shape,dtype=declared.__args__
                    self_dtype=np.dtype(dtype.__args__[0])
                    if actual.dtype!=self_dtype or actual.shape!=shape:
                        raise TypeError((declared,actual.dtype,actual.shape))
                # Bit transport, not a signed/unsigned numeric conversion.
                args[1].view(np.uint8)[:128]=args[0].view(np.uint8)[1024:1152]
                calls.append(args)
        iron.ExternalFunction=Function
        arena_module=ModuleType('arena_port')
        class Port:
            def __init__(self,arena,placement,*args):self.arena=arena;self.placement=placement
            def reset(self):pass
            def acquire(self,count):
                self.assert_count=count
                frame=self.placement.frame
                # ArenaPort.frame_view uses Type.parse(frame.dtype.value[0]);
                # canonical signless i8 is the signed NumPy byte declaration.
                token=frame.dtype.value[0]
                dtype=np.dtype('int'+token[1:])
                return self.arena[self.placement.offset:self.placement.offset+frame.frame_bytes].view(dtype).reshape(frame.shape)
            def release(self,count):pass
        arena_module.ArenaPort=Port
        arena_module.frame_view=lambda arena,layout: Port(arena,layout).acquire(1)
        with patch.dict(sys.modules,{'shared_program':shared,'aie.iron':iron,'aie.iron.controlflow':flow,'arena_port':arena_module}):
            engine=adaptive_pool_engine();prepared=engine.prepare()
            plan=plan_stage_storage((CORE,),persistent_bytes=64);layout=plan.stage('adaptive_pool')
            arena=np.zeros(plan.arena_bytes,dtype=np.uint8)
            pattern=np.array([0,0x8000,1,0x8001,0x7f80,0xff80,0x7fc0,0xffff],dtype=np.uint16)
            payload=np.resize(pattern,64)
            start=layout.frame('in').offset+1024
            arena[start:start+128]=payload.view(np.uint8)
            binding=SimpleNamespace(arena=arena,locks=tuple(range(7)),cursors=None,parameters=[1]+[0]*13)
            prepared.bind(binding,SimpleNamespace(core=plan),0,1,None)()
            self.assertEqual(len(calls),1)
            out=layout.frame('out').offset
            np.testing.assert_array_equal(arena[out:out+128].view(np.uint16),payload)
            self.assertEqual(calls[0][0].nbytes,INPUT_BYTES)
            self.assertEqual(calls[0][1].nbytes,CORE_OUTPUT_BYTES)

    def test_cold_catalogue_and_frame_limits(self):
        from program_catalogue import ProgramRequest,catalogue
        from adaptive_pool import AdaptivePool,CORE,MEMORY
        from stage_storage import plan_stage_storage,StorageOverflow
        c=catalogue();self.assertEqual(c['engines']['adaptive_pool']['submission_prefix'],'adaptive_pool:')
        request=ProgramRequest.from_dict(dict(schema=1,target=c['target'],profile=c['profile'],engines=[dict(engine='adaptive_pool')]))
        self.assertEqual(request.engine_for('adaptive_pool').name,'adaptive_pool')
        self.assertEqual(AdaptivePool(16).key,'adaptive_pool_n16')
        for value in (0,17,True):
            with self.assertRaises(ValueError):AdaptivePool(value)
        for stage in (CORE,MEMORY):
            self.assertNotIsInstance(plan_stage_storage((stage,),persistent_bytes=64),StorageOverflow)

    def test_actual_constructor_event_fence_and_publication_guards(self):
        source=(ROOT/'xdna_train/_native/adaptive_pool_execution.inc').read_text()
        a=source.index('const ExecutorContract contract{');contract=source[a:source.index('\nstruct Exec',a)]
        a=source.index('  Exec(size_t event,');ctor=source[a:source.index('  bool prepare_metadata()',a)]
        a=source.index('  bool shape_current()');shape=source[a:source.index('  bool prepare_data()',a)]
        a=source.index('  void results()');results=source[a:source.index('\n};',a)]
        grid=grid_source();grid=grid[:-3]+r'''
 at::Tensor rows_tensor(std::shared_ptr<Conv3x3wPacked>,int64_t,int,bool zero,bool)const{assert(zero);return {};}
};
'''
        code=r'''
#include "adaptive_pool.h"
#include "step_graph.h"
#include "window_stream.h"
#include "execution_pipeline.h"
#include <cassert>
#include <functional>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
struct Conv3x3wPacked{};struct RowValue{bool zero_channels=false;};struct VirtualValue{std::shared_ptr<RowValue>rows=std::make_shared<RowValue>();};
namespace at {struct Tensor{int epoch=7;bool view=true,neg=false,conj=false;std::shared_ptr<VirtualValue>value=std::make_shared<VirtualValue>();
 bool is_neg()const{return neg;}bool is_conj()const{return conj;}};}
auto virtual_value_of(const at::Tensor&t){return t.value;}
struct DeferredNode{at::Tensor self;};
namespace chain_match {const at::Tensor*tensor_arg(const DeferredNode&n,int argument){return argument==1?&n.self:nullptr;}}
struct PublishedRowSource{int version=7;};
bool published_rows_current(const at::Tensor&t,const PublishedRowSource&s){return t.epoch==s.version;}
bool tensor_view_matches(const at::Tensor&t,const step_graph::Tensor&){return t.view;}
bool fenced=false;int publications=0;
void finish_node(DeferredNode&,std::vector<at::Tensor>values){assert(fenced && values.size()==1 && values[0].value->rows->zero_channels);++publications;}
constexpr int64_t kSumGroupRows=4096,kConv3x3wMaxWidth=64,kConv3x3wWinRows=198;
struct R {static constexpr int64_t kGroupOutRows=2048;static int64_t ceil_div(int64_t a,int64_t b){return (a+b-1)/b;}};
using WindowStream=window_stream::Descriptor;
struct SourceRegionOverflow:std::runtime_error{using std::runtime_error::runtime_error;};
''' +grid+r'''
struct ExecutorContract{const char*what;const char*metadata;const char*prepare;const char*submission;std::function<bool()>enabled;};
namespace adaptive_pool_exec {
''' +contract+r'''
struct ExecBase {
 const ExecutorContract&contract;const std::vector<std::shared_ptr<DeferredNode>>&order;
 std::shared_ptr<const step_graph::Dataflow>provenance;std::optional<size_t>read_event=0;bool fell_back=false;
 ExecBase(const std::vector<std::shared_ptr<DeferredNode>>&o,size_t,const ExecutorContract&c,std::shared_ptr<const step_graph::Dataflow>f):contract(c),order(o),provenance(std::move(f)){
  assert(&c==&adaptive_pool_exec::contract && c.enabled());}
 virtual bool sources_ready()const{return true;}
 bool producer_fell_back(const step_graph::Read&)const{return fell_back;}
 bool skip(const char*)const{return false;}
 virtual bool run()=0;
};
struct Exec:ExecBase {
 size_t node;adaptive_pool::SweepPlan operation;step_graph::Read read;Grid grid;window_inputs::OutputBuffer output;
 std::optional<PublishedRowSource>source=PublishedRowSource{};std::optional<at::Tensor>tensor=at::Tensor{};
 std::shared_ptr<Conv3x3wPacked>result=std::make_shared<Conv3x3wPacked>();
 bool load=true;int change=0;
''' +ctor+shape+r'''
 bool prepare_data(){return true;}void lower(){}bool load_programs(){return load;}bool run_prerequisites(){return true;}
 bool host_objects(){return true;}bool bind(){return true;}
 void dispatch(){fenced=true;if(change==1)++tensor->epoch;if(change==2)tensor->view=false;
  if(change==3)tensor->neg=true;if(change==4)order[node]->self.view=false;}
''' +results+r'''
};
}
int main(){using namespace step_graph;
 for(bool back:{false,true}){
  Tensor x;x.sid=1;x.dtype="BFloat16";x.sizes={1,64,4,4};x.strides={1024,16,4,1};Tensor dy=x;dy.sid=2;dy.sizes={1,64,7,7};dy.strides={3136,49,7,1};
  Graph g(1);Value a;a.kind=Value::Tensor_;a.t=back?dy:x;Value b;b.kind=Value::Tensor_;b.t=x;g[0].args={a,b};
  auto flow=std::make_shared<const Dataflow>(trace(g));std::vector<std::shared_ptr<DeferredNode>>order{std::make_shared<DeferredNode>()};
  for(int change=0;change<=4;++change){order[0]->self.view=true;fenced=false;publications=0;
   adaptive_pool_exec::Exec e(0,adaptive_pool::SweepPlan({1,64,4,4},7,7,back),order,flow);e.change=change;
   bool threw=false;try{e.run();}catch(const std::runtime_error&){threw=true;}
   assert(threw==(change>0 && (change!=4 || back)));assert(publications==(threw?0:1));
  }
  adaptive_pool_exec::Exec e(0,adaptive_pool::SweepPlan({1,64,4,4},7,7,back),order,flow);
  // A pool may decline after this consumer was selected. The shared
  // run_prepared gate checks the producer outcome before prepare_data.
  e.fell_back=true;fenced=false;publications=0;
  assert(!e.sources_ready() && !fenced && publications==0);
  e.fell_back=false;assert(e.sources_ready());
  fenced=false;publications=0;e.load=false;assert(!e.run() && !fenced && publications==0);
  e.read_event=1;bool rejected=false;try{e.run();}catch(const std::runtime_error&){rejected=true;}assert(rejected && publications==0);
 }
}
'''
        binary=self.build(code);ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=15)
        self.assertEqual(ran.returncode,0,ran.stderr)

    def test_declined_pool_host_rows_block_selected_adaptive(self):
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
        adaptive=(ROOT/'xdna_train/_native/adaptive_pool_execution.inc').read_text()
        a=native.index('    const bool eager_host_pool =');host_pool=native[a:native.index('\n    auto fallback = prepared.find',a)]
        a=native.index('        if (eager_host_pool ||');record=native[a:native.index('\n      }',a)]
        a=chain.index('  bool producer_fell_back(');query=chain[a:chain.index('\n  size_t saved_consumer',a)]
        a=adaptive.index('  bool sources_ready() const override');ready=adaptive[a:adaptive.index('  bool prepare_data()',a)]
        code=r'''
#include "step_graph.h"
#include "execution_pipeline.h"
#include <atomic>
#include <cassert>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
struct Schema {std::string value;const std::string& name()const{return value;}};
struct Op {Schema value;const Schema& schema()const{return value;}};
struct Node {bool done=false;bool prepared_results=false;Op op;};
struct Allocation {std::atomic<bool> pending_value{false};int coherency=0;};
struct XdnaCoherency {static constexpr int HostDirty=1;};
struct Base {
 const std::vector<std::unordered_set<int64_t>>* host_producers=nullptr;
''' +query+r'''
 virtual bool sources_ready()const{return true;}
 bool skip(const char*)const{return false;}
};
struct Consumer:Base {step_graph::Read read;
''' +ready+r'''
};
int main(){
 step_graph::Tensor t;t.sid=42;t.sizes={8,512,4,4};
 step_graph::Read read{t,{0,{}},size_t(0)};
 std::vector<std::shared_ptr<Node>> order{std::make_shared<Node>()};
 order[0]->op.value.value="aten::max_pool2d_with_indices";
 std::unordered_map<size_t,int> lazy;std::vector<std::unordered_set<int64_t>> fell_back(1);
 Consumer consumer;consumer.read=read;consumer.host_producers=&fell_back;
 // Selection has already happened; the pool submission now declines.
 assert(consumer.sources_ready());const size_t i=0;
''' +host_pool+r'''
 // Eager pool writes host-computed rows in an NPU BO, then the dispatcher
 // snapshots its outcome before the consumer's prepared event.
 Allocation instance;auto* allocation=&instance;const int64_t sid=42;
 const bool pending_host=false,host_rows=false,virtual_value=true;
''' +record+r'''
 assert(!consumer.sources_ready());
 // A device-completed pool with the same apparent row state is not host.
 fell_back[0].clear();order[0]->done=true;
 {
''' +host_pool+r'''
''' +record+r'''
 }
 assert(consumer.sources_ready());
}
'''
        binary=self.build(code);ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=15)
        self.assertEqual(ran.returncode,0,ran.stderr)

    def test_actual_stream_factory_and_finite_controller_bounds(self):
        import ast
        import inspect
        from types import SimpleNamespace,ModuleType
        from unittest.mock import patch
        import numpy as np
        from program_catalogue import ProgramRequest,WindowRequest,STREAM_ABI
        from adaptive_pool import CORE,MEMORY,INPUT_BYTES,OUTPUT_BYTES
        from stage_storage import plan_stage_storage
        tree=ast.parse((ROOT/'xdna_train/_designs/program_streams.py').read_text())
        selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('bind_stream_options','create_program_stream')]
        scope=dict(inspect=inspect,np=np,WindowRequest=WindowRequest,STREAM_ABI=STREAM_ABI,
                   ProgramStream=lambda key,argument_types,emit:SimpleNamespace(key=key,argument_types=argument_types,emit=emit))
        exec(compile(ast.Module(body=selected,type_ignores=[]),'actual_stream_factory','exec'),scope)
        direction=SimpleNamespace(MM2S='read',S2MM='write')
        aie=ModuleType('aie.dialects.aie');aie.DMAChannelDir=direction
        aiex=ModuleType('aie.dialects.aiex');aiex.npu_write32=lambda **kw:None
        core=plan_stage_storage((CORE,),persistent_bytes=64);memory=plan_stage_storage((MEMORY,),persistent_bytes=64)
        for count in (1,2,15,16):
            capacities={'source':count*INPUT_BYTES,'target':count*OUTPUT_BYTES};tasks=[];retired=[];completion=[]
            cores=[];memories=[]
            for col in range(8):
                group=[]
                for row in range(4):
                    name=f'core{col}:{row}';capacities[name]=core.arena_bytes
                    group.append(SimpleNamespace(tile=(col,row+2),arena=name,locks=tuple(range(7)),parameters=[0]*14))
                cores.append(group);name=f'memory{col}';capacities[name]=memory.arena_bytes
                memories.append(SimpleNamespace(tile=(col,1),arena=name,locks=tuple(range(12))))
            def configure(tile,direction,channel,frames,**kw):
                for frame in frames:self.assertLessEqual(frame.offset+frame.length,capacities[frame.data])
                task=SimpleNamespace(tile=tile,direction=direction,channel=channel,frames=frames,**kw);tasks.append(task);return task
            dma=SimpleNamespace(configure=configure,start=lambda *args:None,retire_drained=lambda all_tasks,sinks:retired.extend(sinks))
            program=SimpleNamespace(array=SimpleNamespace(cores=cores,memory=memories,shims=[(c,0) for c in range(8)]),
                placement=SimpleNamespace(core=core,memory=memory),select_engine=lambda name:self.assertEqual(name,'adaptive_pool'),
                complete_stage=lambda *a,**kw:completion.append((a,kw)))
            request=ProgramRequest.from_dict(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',engines=[dict(engine='adaptive_pool')]))
            stream=scope['create_program_stream'](request,'adaptive_pool',{'tasks':count})
            with patch.dict(sys.modules,{'aie.dialects.aie':aie,'aie.dialects.aiex':aiex}):
                stream.emit(program,dma,'source',None,'target',None,'marker')
            self.assertEqual(stream.key,f'adaptive_pool_n{count}')
            self.assertEqual(cores[0][0].parameters,[count]+[0]*13)
            self.assertTrue(all(binding.parameters==[0]*14 for group in cores[1:] for binding in group))
            self.assertEqual(len(retired),1);self.assertEqual(len(completion),1)
            self.assertEqual(retired[0].frames[0].length,count*OUTPUT_BYTES)
            self.assertEqual(completion[0][0][3],1<<28)

    @unittest.skipUnless(TORCH_ORACLE,'explicit CPU Torch oracle interpreter required')
    def test_actual_kernel_against_aten_adversarial_and_meta(self):
        os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
        import torch
        import torch.nn.functional as F
        torch.set_num_threads(2)
        binary=self.build('#include "adaptive_pool_kernel.cc"',True)
        lib=ctypes.CDLL(str(binary));kernel=lib.adaptive_pool_frame
        kernel.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        corpus=torch.tensor([0,0x8000,1,0x8001,0x007f,0x0080,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0x7f81,0x4380,0x3f80,0xc380,0x3f80],dtype=torch.int32)
        for ih,iw,oh,ow in ((4,4,7,7),(8,4,2,2),(2,2,1,1),(1,1,4,4),(4,8,6,9),(5,5,3,3)):
            source=corpus.repeat((64*max(ih*iw,oh*ow)+15)//16)
            for backward in (False,True):
                h,w=(oh,ow) if backward else (ih,iw)
                words=source[:64*h*w].reshape(1,64,h,w).to(torch.int16).contiguous()
                cancellation=torch.tensor([256.,1.,-256.,1.],dtype=torch.bfloat16).view(torch.int16)
                words[:,32:]=cancellation.repeat((32*h*w+3)//4)[:32*h*w].reshape(1,32,h,w)
                tensor=words.view(torch.bfloat16)
                ref=(torch.ops.aten._adaptive_avg_pool2d_backward(tensor,torch.zeros(1,64,ih,iw,dtype=torch.bfloat16))
                     if backward else F.adaptive_avg_pool2d(tensor,(oh,ow)))
                out=torch.empty_like(ref);outbits=out.view(torch.int16)
                for y in range(out.shape[2]):
                    for x in range(out.shape[3]):
                        terms=[]
                        if backward:
                            for yy in range(oh):
                                for xx in range(ow):
                                    y0=yy*ih//oh;y1=((yy+1)*ih+oh-1)//oh;x0=xx*iw//ow;x1=((xx+1)*iw+ow-1)//ow
                                    if y0<=y<y1 and x0<=x<x1:terms.append((yy,xx,y1-y0,x1-x0))
                        else:
                            y0=y*ih//oh;y1=((y+1)*ih+oh-1)//oh;x0=x*iw//ow;x1=((x+1)*iw+ow-1)//ow
                            for yy in range(y0,y1):
                                for xx in range(x0,x1):terms.append((yy,xx,y1-y0,x1-x0))
                        frame=(ctypes.c_uint16*4608)();result=(ctypes.c_uint16*256)();frame[0]=backward;frame[1]=len(terms)
                        for t,(yy,xx,hy,wx) in enumerate(terms):
                            frame[2+2*t]=hy;frame[3+2*t]=wx
                            for c in range(64):frame[512+t*64+c]=int(words[0,c,yy,xx])&65535
                        kernel(frame,result)
                        for c in range(64):outbits[0,c,y,x]=ctypes.c_int16(result[c]).value
                torch.testing.assert_close(out,ref,rtol=0,atol=0,equal_nan=True)
        meta=torch.empty((1,64,4,4),device='meta',dtype=torch.bfloat16)
        self.assertEqual(tuple(F.adaptive_avg_pool2d(meta,(7,7)).shape),(1,64,7,7))
        self.assertEqual(tuple(torch.ops.aten._adaptive_avg_pool2d_backward(torch.empty((1,64,7,7),device='meta',dtype=torch.bfloat16),meta).shape),(1,64,4,4))


if __name__=='__main__':unittest.main()
