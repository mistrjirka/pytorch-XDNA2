"""BF16 P/M/V gather destinations preserve bits and legacy G ABI."""
from pathlib import Path
import dataclasses
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from field_gradient import FieldGradient
from bf16_gradient import emit_gradient_gather,Widen
from flat_weight_pack import STATE_WORDS,CHUNK
from state_rows import VALUES,REGION

class StateOrderInputsTest(unittest.TestCase):
 def test_actual_cpp_python_roles_orders_and_legacy_controls(self):
  code=r'''
#include "field_gradient_layout.h"
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){
 int role=std::stoi(argv[1]),destination=std::stoi(argv[2]),direction=std::stoi(argv[3]);
 const bool from_native=direction!=0,to_native=direction!=1;
 state_fields::Order from=state_fields::Flat{},to=state_fields::Flat{};
 if(from_native)from=state_fields::Native{256,128};
 if(to_native)to=state_fields::Native{128,256};
 field_gradient_layout::Source source{294912,state_fields::Field(role),from};
 const field_gradient_layout::Window legacy{source,to,32,2};
 const field_gradient_layout::Window window{source,to,32,2,state_fields::Field(destination)};
 if(window.controls!=legacy.controls)return 3;
 for(const auto& phase:window.phases())std::cout<<window.key(phase)<<"\n"<<window.args(phase)<<"\n";
 std::cout<<"HEADERS\n";const auto* data=reinterpret_cast<const unsigned char*>(window.controls.data());
 for(size_t i=0;i<window.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(data[i]);
 std::cout<<"\n";
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'state.cpp',Path(directory)/'state';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   for direction in range(3):
    for source_role in range(3):
     for target_role in range(3):
      from_cin,from_cout=(256,128) if direction else (0,0)
      to_cin,to_cout=(128,256) if direction!=1 else (0,0)
      spec=FieldGradient(294912,source_role,from_cin,from_cout,to_cin,to_cout,32,2,gradient_field_destination=target_role)
      legacy=dataclasses.replace(spec,gradient_field_destination=-1)
      self.assertEqual(spec.headers(),legacy.headers())
      self.assertNotIn('_b',legacy.key)
      lines=subprocess.check_output([str(binary),str(source_role),str(target_role),str(direction)],text=True).splitlines()
      phases=[('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]
      for phase,index in phases:
       current=dataclasses.replace(spec,gradient_field_phase=phase,gradient_field_window=index)
       self.assertEqual('parameter_pack_'+lines.pop(0),current.key)
       flags=shlex.split(lines.pop(0));options=dict(zip(flags[::2],flags[1::2]))
       self.assertEqual(int(options['--gradient-field-destination']),target_role)
      self.assertEqual(lines.pop(0),'HEADERS');self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers())
  for invalid in (-2,3,True):
   with self.assertRaises(ValueError):FieldGradient(16,0,count=1,gradient_field_destination=invalid)

 def test_bf16_finish_never_widens_or_writes_other_fields(self):
  # Exact bit-pattern witness includes signed zero and signaling/quiet NaNs.
  bits=(0,0x8000,1,0x7f81,0x7fc1,0xffff,0x3f80,0xbf80)
  for source_role in range(3):
   for target_role in range(3):
    spec=FieldGradient(600,source_role,count=3,gradient_field_destination=target_role)
    frames=[];copies={};fences=[];done_tokens=[0]
    def run(program,dma,output,scratch,shape):
     self.assertNotIsInstance(shape,Widen);frames.append(shape);done_tokens[0]+=1
    def complete():
     # worker_completion consumes a done token; DMA copies do not produce one.
     self.assertGreater(done_tokens[0],0,'completion waits without a worker dispatch')
     done_tokens[0]-=1;fences.append(True)
    def copy(program,dma,source,target,length,src,dst):
     self.assertEqual((source,target),('output','output'))
     self.assertEqual(length,VALUES*2)
     for i in range(length//2):copies[(dst//2)+i]=bits[(src//2+i)%len(bits)]
    with patch('bf16_gradient.run_parameter_frames',run),patch('bf16_gradient.copy_bytes',copy):
     emit_gradient_gather(None,None,None,None,'output','scratch',spec,complete)
    self.assertEqual(len(frames),1);self.assertEqual(len(fences),1)
    self.assertEqual(done_tokens[0],0)
    expected={}
    for tile in range(spec.count):
     base=REGION//2+(tile//4)*STATE_WORDS+(2+target_role)*CHUNK+(tile%4)*VALUES
     for i in range(VALUES):expected[base+i]=bits[(tile*VALUES+i)%len(bits)]
    self.assertEqual(copies,expected)

 def test_partial_writable_metadata_requires_real_root(self):
  planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
  start=planner.index('bool optimizer_writable(')
  admission=planner[start:planner.index('bool optimizer_plain(',start)]
  code=r'''
#include "step_graph.h"
#include "adam_layout.h"
#include "state_field_view.h"
#include <cassert>
using namespace step_graph;
'''+admission+r'''
int main(){
 Tensor p;p.sizes={128,128,3,3};p.strides={1152,9,3,1};p.dtype="BFloat16";
 auto g=p,m=p,v=p;assert(optimizer_param_ok(p,g,m,v));
 // Actual M read from root[128,256,3,3][:,64:192]. It is writable,
 // so an input-only mover cannot retag this as a small whole root.
 m.strides={2304,9,3,1};m.offset=576;
 assert(!optimizer_param_ok(p,g,m,v) && !optimizer_flat_ok(p,g,m,v));
 m.offset=0;assert(!optimizer_param_ok(p,g,m,v) && !optimizer_flat_ok(p,g,m,v));
 m.field_root=FieldRoot{294912,1,256,128};
 assert(optimizer_param_ok(p,g,m,v));
 m.offset=576;assert(optimizer_param_ok(p,g,m,v));
 m.strides={0,9,3,1};assert(!optimizer_param_ok(p,g,m,v));
 m.strides={2304,9,3,1};m.offset=294911;assert(!optimizer_param_ok(p,g,m,v));
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'partial.cpp',Path(directory)/'partial';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

 def test_actual_capture_fences_role_swaps_before_publication(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  start=native.index('struct StateInputCapture {')
  actual=native[start:native.index('std::shared_ptr<const StateFieldValue> overlay_state_root(',start)]
  code=r'''
#include "field_gradient_layout.h"
#include <array>
#include <cassert>
#include <functional>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
constexpr int64_t kChunk=1024,kInObj=5120;
using StateField=state_fields::Field;using StateFieldOrder=state_fields::Order;
struct Buffer {std::array<uint16_t,3>fields{};void*bo=this;};using Conv3x3wPacked=Buffer;
struct StateFieldValue {
 std::shared_ptr<Buffer>state;int64_t first,values;int stamp;StateField field;StateFieldOrder order;
 StateFieldValue(std::shared_ptr<Buffer>s,int64_t f,int64_t n,int version,StateField role,StateFieldOrder o)
  :state(std::move(s)),first(f),values(n),stamp(version),field(role),order(o){}
};
namespace at {
struct Shape {std::vector<int64_t>vec()const{return {1};}};
struct Tensor {std::shared_ptr<const StateFieldValue>source;
 int64_t storage_offset()const{return 0;} int64_t numel()const{return 1;}
 Shape sizes()const{return {};} Shape strides()const{return {};}
};}
auto writable_state_field_input(const at::Tensor& t){return t.source;}
namespace program_selection {struct Program {};}
namespace chain_exec {using StreamList=std::vector<int>;using Targets=int;}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
std::vector<std::function<void()>>copies;int submissions=0,allocations=0;
std::function<void()>during;
auto own_buffer(size_t){++allocations;return std::make_shared<Buffer>();}
template<class Source>void append_gradient_gather_input(const Source& source,Buffer& input,size_t,int,
 const at::Tensor&,StateFieldOrder,int64_t,int64_t,const std::shared_ptr<Buffer>& destination,
 const std::shared_ptr<const program_selection::Program>&,chain_exec::StreamList&,std::vector<int>&,
 WeightUpdateOwners&,std::vector<std::shared_ptr<Buffer>>&,std::optional<StateField> field) {
 assert(field==StateField::Parameter);
 copies.push_back([&,destination,role=source.root.field]{destination->fields[0]=input.fields[size_t(role)];});
}
void submit_weight_update(const chain_exec::StreamList&,const std::vector<int>&,const WeightUpdateOwners&,void*,const char*) {
 ++submissions;for(const auto& copy:copies)copy();if(during)during();copies.clear();
}
'''+actual+r'''
int main(){
 auto original=std::make_shared<Buffer>();original->fields={0x7fc1,0x8000,0x3f80};
 std::array<at::Tensor,3>tensors;
 std::array<std::shared_ptr<const StateFieldValue>,3>results;
 const std::array<StateField,3>roles{StateField::FirstMoment,StateField::Parameter,StateField::SecondMoment};
 std::vector<StateInputCapture>inputs;
 for(size_t r=0;r<3;++r){
  tensors[r].source=std::make_shared<StateFieldValue>(original,0,1,7,roles[r],state_fields::Flat{});
  results[r]=tensors[r].source;inputs.push_back({&tensors[r],tensors[r].source,state_fields::Flat{},&results[r]});
 }
 auto program=std::make_shared<const program_selection::Program>();
 during=[&]{for(size_t r=0;r<3;++r)assert(results[r]==tensors[r].source);};
 capture_state_inputs(inputs,program);assert(submissions==1 && allocations==3);
 const std::array<uint16_t,3>expected{0x8000,0x7fc1,0x3f80};
 for(size_t r=0;r<3;++r){assert(results[r]->state!=original && results[r]->field==StateField::Parameter);
  assert(results[r]->state->fields[0]==expected[r] && results[r]->stamp==7);}
 assert((original->fields==std::array<uint16_t,3>{0x7fc1,0x8000,0x3f80}));
 for(size_t r=0;r<3;++r)original->fields[r]=results[r]->state->fields[0];
 assert(original->fields==expected); // Bit-exact same-State P/M swap.
 bool rejected=false;try{capture_state_inputs(inputs,{});}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && submissions==1);
 during=[&]{tensors[0].source.reset();};
 rejected=false;try{capture_state_inputs(inputs,program);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && submissions==2); // No result pointer published before fence/recheck.
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'capture.cpp',Path(directory)/'capture';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

if __name__=='__main__':unittest.main()
