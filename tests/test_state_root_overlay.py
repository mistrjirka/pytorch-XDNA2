"""Checked writable selections and full-root bit-preserving mode-3 overlay ABI."""
from pathlib import Path
import dataclasses
import shlex
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from field_gradient import FieldGradient
from mapped_weight_pack import state_ordinal
from flat_weight_pack import CHUNK,STATE_WORDS

class StateRootOverlayTest(unittest.TestCase):
 def test_actual_cpp_python_overlay_and_complete_root_bits(self):
  source=r'''
#include "field_gradient_layout.h"
#include <cassert>
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){
 int mode=std::stoi(argv[1]),old_role=std::stoi(argv[2]),role=std::stoi(argv[3]);
 int64_t n=mode?294912:96;
 state_fields::Order old=state_fields::Flat{},next=state_fields::Flat{};
 if(mode)old=state_fields::Native{256,128};
 if(mode==1)next=state_fields::Native{128,128};
 auto view=mode==1 ? state_field_view::View{n,576,{128,128,3,3},{2304,9,3,1}} :
     mode==2 ? state_field_view::View{n,567,{3,5},{2304,9}} : state_field_view::View{n,3,{2,3},{20,2}};
 field_gradient_layout::OverlaySource layout{{n,state_fields::Field(old_role),old},{view.values,state_fields::Field(role),next},view};
 const bf16_gradient::Window<field_gradient_layout::OverlaySource> window{layout,old,0,mode?32u:1u,state_fields::Field(role)};
 for(const auto& phase:window.phases())std::cout<<window.key(phase)<<"\n"<<window.args(phase)<<"\n";
 std::cout<<"HEADERS\n";
 auto* bytes=reinterpret_cast<const unsigned char*>(window.controls.data());
 for(size_t i=0;i<window.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
 std::cout<<"\n";
 const auto selected=view.inverse();
 for(int64_t logical=0;logical<n;++logical){
  const auto index=selected[size_t(logical)];
  assert(layout.word(logical)==(index<0?layout.root.word(logical):layout.root.bytes()/2+layout.updated.word(index)));
  if(logical>100)break;
 }
 bool rejected=false;
 try{(void)state_field_view::View{8,0,{2,2},{1,1}}.inverse();}catch(const std::invalid_argument&){rejected=true;}
 assert(rejected);
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'overlay.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   for mode in range(3):
    n=294912 if mode else 96
    for old_role in range(3):
     for role in range(3):
      descriptor=(f'{role},128,128,4,576,128,128,3,3,2304,9,3,1' if mode==1 else
                  f'{role},0,0,2,567,3,5,2304,9' if mode==2 else f'{role},0,0,2,3,2,3,20,2')
      spec=FieldGradient(n,old_role,256 if mode else 0,128 if mode else 0,256 if mode else 0,128 if mode else 0,
                         count=32 if mode else 1,gradient_field_destination=role,gradient_field_overlay=descriptor)
      lines=subprocess.check_output([str(binary),str(mode),str(old_role),str(role)],text=True).splitlines()
      for phase,index in [('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]:
       current=dataclasses.replace(spec,gradient_field_phase=phase,gradient_field_window=index)
       self.assertEqual('parameter_pack_'+lines.pop(0),current.key)
       flags=shlex.split(lines.pop(0));options=dict(zip(flags[::2],flags[1::2]))
       self.assertEqual(options['--gradient-field-overlay'],descriptor)
      self.assertEqual(lines.pop(0),'HEADERS');self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers());self.assertFalse(lines)
      # Two updates: exact whole-root reference, including untouched signaling
      # NaNs/signed zeros. No arithmetic is performed by this mover.
      inverse=spec.overlay[4]
      roots=[(i*4051+37)&65535 for i in range(n)]
      saved=roots.copy()
      for step in range(2):
       previous=roots.copy()
       updated=[(i*17+step*313+role)&65535 for i in range(spec.overlay[3].values)]
       for logical in range(n):
        word=spec.source_word(logical)
        if logical in inverse:
         selected=inverse[logical]
         ordinal=state_ordinal(selected,128 if mode==1 else 0,128 if mode==1 else 0,mode==1)
         self.assertEqual(word,spec.root_bytes//2+(ordinal//CHUNK)*STATE_WORDS+(2+role)*CHUNK+ordinal%CHUNK)
         roots[logical]=updated[selected]
        else:
         self.assertLess(word,spec.root_bytes//2)
         self.assertEqual(roots[logical],previous[logical])
       self.assertEqual(saved,[(i*4051+37)&65535 for i in range(n)])
 def test_actual_runtime_overlay_keeps_old_root_separate(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  start=native.index('std::shared_ptr<const StateFieldValue> overlay_state_root(')
  actual=native[start:native.index('allocation_version::Stamp finish_state_root(',start)]
  source=r'''
#include "field_gradient_layout.h"
#include <cassert>
#include <functional>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
constexpr int64_t kChunk=1024,kInObj=5120;
using StateField=state_fields::Field;using FlatStateOrder=state_fields::Flat;
struct Conv3x3wPacked {std::vector<uint16_t>data;size_t bytes;void*bo=this;
 explicit Conv3x3wPacked(size_t n):data(n/2),bytes(n){}};
struct StateFieldValue {
 std::shared_ptr<Conv3x3wPacked>state;int64_t first,values;int stamp;StateField field;state_fields::Order order;
 StateFieldValue(std::shared_ptr<Conv3x3wPacked>s,int64_t f,int64_t n,int v,StateField role,state_fields::Order o)
 :state(s),first(f),values(n),stamp(v),field(role),order(o){}
};
namespace at {
struct Shape {std::vector<int64_t>items;auto vec()const{return items;}};
struct Tensor {int epoch=7;int64_t storage_offset()const{return 3;}
 Shape sizes()const{return {{2,3}};} Shape strides()const{return {{20,2}};}};
}
int*allocation_from_tensor(const at::Tensor&t){return const_cast<int*>(&t.epoch);}
bool allocation_matches(int version,int actual){return version==actual;}
namespace program_selection {struct Program {int role;};}
namespace chain_exec {using StreamList=std::vector<int>;using Targets=int;}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
std::vector<std::function<void()>>pending;int submissions=0;
auto own_buffer(size_t bytes){return std::make_shared<Conv3x3wPacked>(bytes);}
void append_state_field_input(const StateFieldValue& source,int64_t first,int64_t,StateField field,
 const std::shared_ptr<Conv3x3wPacked>&destination,const std::shared_ptr<const program_selection::Program>&program,
 chain_exec::StreamList&,std::vector<int>&,WeightUpdateOwners&){
 assert(program && program->role==1);
 pending.push_back([source,first,field,destination]{
  field_gradient_layout::Source layout{source.values,source.field,source.order};
  for(int64_t i=0;i<source.values;++i)destination->data[size_t(first*kInObj)+(2+size_t(field))*kChunk+size_t(i)]=
      source.state->data[size_t(source.first*kInObj)+layout.word(i)];
 });
}
template<class Source>void append_gradient_gather_input(const Source& layout,Conv3x3wPacked& input,size_t,int,
 const at::Tensor&,state_fields::Order,int64_t,int64_t values,const std::shared_ptr<Conv3x3wPacked>&destination,
 const std::shared_ptr<const program_selection::Program>&program,chain_exec::StreamList&,std::vector<int>&,
 WeightUpdateOwners&,std::vector<std::shared_ptr<Conv3x3wPacked>>&,StateField field){
 assert(program && program->role==2);
 pending.push_back([layout,&input,values,destination,field]{for(int64_t i=0;i<values;++i)
  destination->data[(2+size_t(field))*kChunk+size_t(i)]=input.data[layout.word(i)];});
}
void submit_weight_update(const chain_exec::StreamList&,const std::vector<int>&,const WeightUpdateOwners&,void*,const char*){
 ++submissions;for(const auto&copy:pending)copy();pending.clear();
}
'''+actual+r'''
int main(){
 auto old=own_buffer(kInObj*2),next=own_buffer(kInObj*2);
 for(size_t i=0;i<old->data.size();++i)old->data[i]=uint16_t(i*17+31);
 for(size_t i=0;i<next->data.size();++i)next->data[i]=uint16_t(i*31+71);
 const auto saved=old->data;
 auto copy=std::make_shared<const program_selection::Program>(program_selection::Program{1});
 auto gather=std::make_shared<const program_selection::Program>(program_selection::Program{2});
 at::Tensor tensor;
 for(int role=0;role<3;++role){
  const StateFieldValue root{old,0,96,7,StateField::SecondMoment,FlatStateOrder{}};
  const StateFieldValue updated{next,0,6,7,StateField(role),FlatStateOrder{}};
  const auto output=overlay_state_root(tensor,root,updated,gather,copy);
  assert(output->values==96 && output->field==StateField(role) && output->state!=old && output->state!=next);
  const auto inverse=state_field_view::View{96,3,{2,3},{20,2}}.inverse();
  for(size_t i=0;i<96;++i){const auto selected=inverse[i];
   assert(output->state->data[(2+role)*kChunk+i]==(selected<0?old->data[4*kChunk+i]:next->data[(2+role)*kChunk+selected]));}
  assert(old->data==saved);
 }
 assert(submissions==3);
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'runtime.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
   self.assertEqual(result.returncode,0,result.stderr)

 def test_actual_context_key_distinguishes_selection_and_owner_order_role(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  start=native.index('std::string state_selection_key(const at::Tensor& tensor) {')
  actual=native[start:native.index('std::shared_ptr<const StateFieldValue> writable_state_field_input(',start)]
  source=r'''
#include "step_graph.h"
#include <cassert>
std::optional<step_graph::FieldRoot>root=step_graph::FieldRoot{96,0,0,0};
auto field_root_metadata(void*){return root;}
namespace at {struct Tensor {
 std::vector<int64_t>shape{2,3},steps{20,2};int64_t offset=3;
 int64_t storage_offset()const{return offset;}const auto&sizes()const{return shape;}const auto&strides()const{return steps;}
 struct Storage{void*unsafeGetStorageImpl()const{return nullptr;}};
 Storage storage()const{return {};}
};}
'''+actual+r'''
int main(){at::Tensor t;const auto original=state_selection_key(t);
 ++t.offset;assert(state_selection_key(t)!=original);--t.offset;
 ++t.steps[0];assert(state_selection_key(t)!=original);--t.steps[0];
 t.shape={3,2};assert(state_selection_key(t)!=original);t.shape={2,3};
 root->field=1;assert(state_selection_key(t)!=original);root->field=0;
 root->values=97;assert(state_selection_key(t)!=original);root->values=96;
 root->cin=128;root->cout=128;assert(state_selection_key(t)!=original);
 root.reset();assert(state_selection_key(t)!=original);
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'key.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++17','-O1','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
   self.assertEqual(result.returncode,0,result.stderr)

 def test_overlap_rejected_and_rank_keys_bounded(self):
  with self.assertRaises(ValueError):
   FieldGradient(8,0,count=1,gradient_field_overlay='0,0,0,2,0,2,2,1,1')
  descriptor='2,0,0,64,0,'+','.join(['1']*64+['0']*64)
  spec=FieldGradient(8,0,count=1,gradient_field_overlay=descriptor)
  self.assertLess(len(spec.key),180)
  self.assertIn('_oh',spec.key)

if __name__=='__main__':unittest.main()
