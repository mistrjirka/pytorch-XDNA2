"""State-field gathers keep exact bits and the canonical row address contract."""
from array import array
from dataclasses import asdict, replace
import ast
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from flat_weight_pack import CHUNK, INPUT_WORDS, STATE_WORDS, gather_state_values
from state_rows import VALUES, Gather, Initialize, StateRows, emit_state_rows


def tag(index):
    return (index*4051+0x8000)&0xffff


def state_bits(spec,tag_value=tag):
    data=array('H',[0x1234])*(spec.state_bytes//2)
    field=(2+spec.row_field)*CHUNK
    if not spec.row_state_order:
        for index in range(spec.source_values):
            data[index//CHUNK*STATE_WORDS+field+index%CHUNK]=tag_value(index)
        return data
    # Decode physical chunks and lanes, independently of the forward ordinal map.
    for chunk in range(spec.source_values//CHUNK):
        group,quad=divmod(chunk,8)
        pair,tap=divmod(group,9)
        co128,ci64=divmod(pair,spec.source_cin//64)
        co32,ci32=divmod(quad,2)
        for lane in range(CHUNK):
            ci8,rest=divmod(lane,256)
            co8,rest=divmod(rest,64)
            ci,co=divmod(rest,8)
            logical=((co128*128+co32*32+co8*8+co)*spec.source_cin+ci64*64+ci32*32+ci8*8+ci)*9+tap
            data[chunk*STATE_WORDS+field+lane]=tag_value(logical)
    return data


def expected_rows(spec,tag_value=tag):
    output=array('H',[0])*spec.total_words
    for b in range(spec.row_batch):
        for c in range(spec.row_channels):
            block,lane=divmod(c,128)
            for y in range(spec.row_height):
                for x in range(spec.row_width):
                    pixel=b*(spec.row_height+2)*spec.wp+y*spec.wp+x+spec.wp+1
                    target=block*spec.block_words+pixel*spec.row_stride+lane
                    logical=((b*spec.row_channels+c)*spec.row_height+y)*spec.row_width+x
                    if spec.row_source_values:
                        coordinates=(b,c,y,x)
                        if spec.row_source_phase_y:
                            phase,channel=divmod(c,spec.row_source_phase_channels)
                            if channel>=spec.row_source_channels:continue
                            py,px=divmod(phase,spec.row_source_phase_x)
                            coordinates=(b,channel,y*spec.row_source_phase_y+py,x*spec.row_source_phase_x+px)
                        if spec.row_source_kernel:
                            channel,tap=divmod(c,spec.row_source_kernel**2)
                            ky,kx=divmod(tap,spec.row_source_kernel)
                            sy=y*spec.row_source_step+ky-spec.row_source_padding
                            sx=x*spec.row_source_step+kx-spec.row_source_padding
                            if not (0<=sy<spec.row_source_height and 0<=sx<spec.row_source_width):continue
                            coordinates=(b,channel,sy,sx)
                        logical=spec.row_source_offset+sum(index*stride for index,stride in zip(coordinates,spec.source_strides))
                    output[target]=tag_value(logical)
    return output


def projected_specs():
    return [
        StateRows(2,2,2,3,51,0,count=1,row_source_values=48,row_source_offset=6,
                  row_source_stride0=24,row_source_stride1=6,row_source_stride2=3,row_source_stride3=1),
        StateRows(128,2,3,3,3211,0,1,count=1,row_source_values=147456,row_source_offset=567,
                  row_source_stride0=1152,row_source_stride1=9,row_source_stride2=3,row_source_stride3=1,
                  row_source_cin=128,row_source_cout=128),
        StateRows(1,3,4,2,35,0,count=1,row_source_values=24,
                  row_source_stride0=24,row_source_stride1=4,row_source_stride2=1,row_source_stride3=12),
        StateRows(2,3,2,2,43,0,count=1,row_source_values=1),
    ]


def phase_specs():
    result=[]
    for b,c,h,w,pad,fy,fx,order in ((2,3,4,6,5,2,3,0),(2,65,4,4,65,2,2,0),(128,2,2,2,2,2,2,1)):
        native=order==1
        shape=(b,pad*fy*fx,h//fy,w//fx)
        result.append(StateRows(*shape,b*(shape[2]+2)*(shape[3]+2)+11,0,order,count=1,
            row_source_values=147456 if native else b*c*h*w,row_source_offset=567 if native else 0,
            row_source_stride0=1152 if native else c*h*w,row_source_stride1=9 if native else h*w,
            row_source_stride2=3 if native else w,row_source_stride3=1,
            row_source_cin=128 if native else 0,row_source_cout=128 if native else 0,
            row_source_phase_y=fy,row_source_phase_x=fx,row_source_phase_channels=pad,
            row_source_channels=c,row_source_height=h,row_source_width=w))
    return result


def window_specs():
    result=[]
    for b,c,h,w,k,step,pad,order,values,offset,strides in (
        (2,3,4,5,3,2,1,0,120,0,(60,20,5,1)),
        (128,2,3,3,5,1,2,1,147456,567,(1152,9,3,1)),
        (2,2,3,3,3,1,0,0,240,31,(120,30,12,2)),
        (2,2,3,5,3,2,1,0,1,0,(0,0,0,0)),
        (1,65,2,3,3,1,1,0,390,0,(390,6,3,1)),
    ):
        oh,ow=(h+2*pad-k)//step+1,(w+2*pad-k)//step+1
        result.append(StateRows(b,c*k*k,oh,ow,b*(oh+2)*(ow+2)+11,0,order,count=1,
            row_source_values=values,row_source_offset=offset,
            row_source_stride0=strides[0],row_source_stride1=strides[1],row_source_stride2=strides[2],row_source_stride3=strides[3],
            row_source_cin=128 if order else 0,row_source_cout=128 if order else 0,
            row_source_kernel=k,row_source_step=step,row_source_padding=pad,
            row_source_channels=c,row_source_height=h,row_source_width=w))
    return result


class StateRowsTest(unittest.TestCase):
    def test_actual_gather_kernel_keeps_payloads_and_bounds(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        source=(ROOT/'xdna_train/_designs/pack_flat_kernel.cc').read_text()
        first=source.index('static inline void write_gathered_state_rows(')
        body=source[first:source.index('// Input:',first)]
        fixture=r'''
#include <array>
#include <cassert>
#include <cstdint>
BODY
int main(){
  std::array<uint16_t,5120> input{};
  std::array<uint16_t,258> output;output.fill(0x31ab);
  for(int i=0;i<256;++i){input[32+i]=i%7?uint16_t(4095-i):0xffff;}
  for(int i=0;i<4096;++i)input[288+i]=uint16_t(i*3917);
  const auto before=input;
  write_gathered_state_rows(input.data(),output.data()+1);
  for(int i=0;i<256;++i)assert(output[i+1]==(input[32+i]==0xffff?0:input[288+input[32+i]]));
  assert(input==before && output.front()==0x31ab && output.back()==0x31ab);
}
'''.replace('BODY',body)
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'gather.cpp';binary=cpp.with_suffix('');cpp.write_text(fixture)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_phase_mapping_rejects_incomplete_or_overflowing_geometry(self):
        from state_rows import FieldView, SpatialPhases
        source=FieldView(1,0,(2,3,4,6),(0,0,0,0))
        for y,x,pad in ((0,2,4),(2,0,4),(2,3,2),(3,2,4),(True,3,4),(2,3,(1<<63)-1)):
            with self.assertRaises(ValueError):SpatialPhases(source,y,x,pad)
        phase=SpatialPhases(source,2,3,4)
        for index in (-1,phase.values):
            with self.assertRaises(ValueError):phase.storage_index(index)
        self.assertEqual([phase.storage_index(i) for i in range(phase.values)],
                         [0 if (i//4)%4<3 else None for i in range(phase.values)])
        for name in ('row_source_values','row_source_phase_y','row_source_phase_x','row_source_phase_channels',
                     'row_source_channels','row_source_height','row_source_width'):
            with self.assertRaises(ValueError):replace(phase_specs()[0],**{name:0})
        with self.assertRaises(ValueError):replace(phase_specs()[0],row_channels=31)

    def test_window_mapping_rejects_invalid_geometry(self):
        from state_rows import FieldView, SpatialWindows
        source=FieldView(1,0,(2,3,4,6),(0,0,0,0))
        for k,step,pad in ((0,1,0),(3,0,1),(3,1,-1),(7,1,0),(True,1,0),(3,1,1<<63),(1<<32,1,1<<31)):
            with self.assertRaises(ValueError):SpatialWindows(source,k,step,pad)
        windows=SpatialWindows(source,3,2,1)
        for index in (-1,windows.values):
            with self.assertRaises(ValueError):windows.storage_index(index)
        for name in ('row_source_values','row_source_kernel','row_source_step','row_source_channels',
                     'row_source_height','row_source_width'):
            with self.assertRaises(ValueError):replace(window_specs()[0],**{name:0})
        with self.assertRaises(ValueError):replace(window_specs()[0],row_source_phase_y=2)
        with self.assertRaises(ValueError):replace(window_specs()[0],row_channels=26)

    def test_flat_native_all_fields_and_zero_padding(self):
        cases=[StateRows(b,c,h,w,b*(h+2)*(w+2)+11,0,order,count=1)
               for b,c,h,w,order in ((2,3,2,3,0),(1,129,1,1,0),(128,128,3,3,1))]
        for base in cases+projected_specs()+phase_specs()+window_specs():
            for field in range(3):
                spec=replace(base,row_field=field)
                actual=state_bits(spec);expected=expected_rows(spec)
                for first in sorted({0,max(0,spec.tile_count-32)}):
                    window=replace(spec,first=first,count=min(32,spec.tile_count-first))
                    frames=array('H',[0])*(33*INPUT_WORDS)
                    headers=array('H');headers.frombytes(window.headers())
                    for i in range(32):
                        start=(i+1)*INPUT_WORDS
                        control=headers[i*288:(i+1)*288]
                        frames[start:start+len(control)]=control
                    for group in window.gathers:
                        self.assertLessEqual(group.view.bytes,1<<28)
                        for piece in group.copies:
                            self.assertGreaterEqual(piece.source*2,group.view.offset)
                            self.assertLessEqual((piece.source+piece.values)*2,group.view.offset+group.view.bytes)
                            frames[piece.target:piece.target+piece.values]=actual[piece.source:piece.source+piece.values]
                    output=array('H')
                    for i in range(window.count):
                        start=(i+1)*INPUT_WORDS
                        output.extend(0 if frames[start+32+j]==0xffff else frames[start+288+frames[start+32+j]] for j in range(VALUES))
                    words=window.target_view.bytes//2
                    self.assertEqual(output[:words],expected[first*VALUES:first*VALUES+words])

    def test_sparse_sources_get_separate_bounded_windows(self):
        # Describe a large owner without allocating or reading any of it.
        spec=StateRows(1,4,1,10_000_000,30_000_006,2,count=32)
        spec=replace(spec,first=(spec.wp+1)*spec.row_stride//VALUES)
        self.assertGreater(len(spec.gathers),1)
        for window in spec.gathers:self.assertLessEqual(window.view.bytes,1<<28)
        self.assertLessEqual(spec.target_view.bytes,32*VALUES*2)

    def test_preparation_phases_do_not_dispatch_before_inputs(self):
        spec=StateRows(1,64,2,2,32,1,count=1,first=1)
        with patch('parameter_pack.initialize_parameter_frames') as initialize, patch('parameter_pack.run_parameter_frames') as run, patch('parameter_pack.copy_spans') as copy:
            emit_state_rows(None,None,None,None,None,None,replace(spec,row_phase='init'))
            initialize.assert_called_once();run.assert_not_called();copy.assert_not_called()
            initialize.reset_mock()
            for window in range(len(spec.gathers)):
                emit_state_rows(None,None,None,None,None,None,replace(spec,row_phase='gather',row_window=window))
            initialize.assert_not_called();run.assert_not_called()
            self.assertEqual(copy.call_count,len(spec.gathers))
            copy.reset_mock()
            emit_state_rows(None,None,None,None,None,None,spec)
            run.assert_called_once()
            spans=list(copy.call_args.args[2])
            self.assertEqual(len(spans),1)
            self.assertEqual(spans[0][2],min(spec.output_bytes,spec.target_view.bytes))

    def test_compiler_waits_for_core_tails_only_after_dispatch(self):
        import inspect
        import numpy as np
        from types import SimpleNamespace
        from program_catalogue import STREAM_ABI, WindowRequest
        tree=ast.parse((ROOT/'xdna_train/_designs/program_streams.py').read_text())
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
                   node.name in ('bind_stream_options','create_program_stream')]
        namespace=dict(np=np,inspect=inspect,STREAM_ABI=STREAM_ABI,WindowRequest=WindowRequest,
                       ProgramStream=lambda key,types,emit:SimpleNamespace(emit=emit))
        exec(compile(ast.Module(body=functions,type_ignores=[]),'actual_stream_factory','exec'),namespace)
        request=SimpleNamespace(engine_for=lambda _:SimpleNamespace(name='parameter_pack'))
        spec=StateRows(1,64,2,2,32,1,count=1,first=1)
        for phase in (replace(spec,row_phase='init'),replace(spec,row_phase='gather'),spec):
            events=[]
            program=SimpleNamespace(complete_stage=lambda *a,**k:events.append('completion'))
            with patch('state_rows.emit_state_rows',side_effect=lambda *a:events.append('body')):
                stream=namespace['create_program_stream'](request,'parameter_pack',asdict(phase))
                stream.emit(program,None,None,None,None,None,None)
            self.assertEqual(events,['body','completion'] if phase.row_phase=='finish' else ['body'])

    def test_native_recipe_matches_compiler_abi(self):
        import json
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        fixture=r'''
#include "state_rows.h"
#include <iostream>
#include <cassert>
int main(){
  using state_field_mapping::SpatialPhases;
  state_field_view::View broadcast(1,0,{2,3,4,6},{0,0,0,0});
  SpatialPhases phase(broadcast,2,3,4);
  for(int64_t i=0;i<phase.values;++i){
    const auto mapped=phase.storage_index(i);
    assert(bool(mapped)==((i/4)%24%4<3));if(mapped)assert(*mapped==0);
  }
  for(auto factors:{std::array<int64_t,3>{0,2,4},{2,0,4},{2,3,2},{3,2,4},{2,3,INT64_MAX}}){
    bool rejected=false;
    try{SpatialPhases bad(broadcast,factors[0],factors[1],factors[2]);}catch(const std::exception&){rejected=true;}
    assert(rejected);
  }
  for(auto index:{int64_t(-1),phase.values}){
    bool rejected=false;try{phase.storage_index(index);}catch(const std::out_of_range&){rejected=true;}assert(rejected);
  }
  for(auto factors:{std::array<int64_t,3>{0,1,0},{3,0,1},{3,1,-1},{7,1,0},{3,1,INT64_MAX},{int64_t(1)<<32,1,int64_t(1)<<31}}){
    bool rejected=false;
    try{state_field_mapping::SpatialWindows bad(broadcast,factors[0],factors[1],factors[2]);}catch(const std::exception&){rejected=true;}
    assert(rejected);
  }
  const state_field_mapping::SpatialWindows windows(broadcast,3,2,1);
  for(auto index:{int64_t(-1),windows.values}){
    bool rejected=false;try{windows.storage_index(index);}catch(const std::out_of_range&){rejected=true;}assert(rejected);
  }
  int64_t b,c,h,w,r,field,order,first,count,root,offset,s0,s1,s2,s3,cin,cout,fy,fx,pad,sc,sh,sw,k,step,padding;
  while(std::cin>>b>>c>>h>>w>>r>>field>>order>>first>>count>>root>>offset>>s0>>s1>>s2>>s3>>cin>>cout>>fy>>fx>>pad>>sc>>sh>>sw>>k>>step>>padding){
    try{
      state_fields::Order layout=state_fields::Flat{};
      if(order==1)layout=state_fields::Native{root?cin:c,root?cout:b};
      if(order<0 || order>1 || first<0 || count<0)throw std::invalid_argument("bad protocol");
      std::optional<state_field_mapping::Read> source;
      if(root){
        auto shape=(fy || k) ? std::array<int64_t,4>{b,sc,sh,sw} : std::array<int64_t,4>{b,c,h,w};
        state_field_view::View view(root,offset,shape,{s0,s1,s2,s3});
        if(fy)source=state_field_mapping::SpatialPhases(view,fy,fx,pad);
        else if(k)source=state_field_mapping::SpatialWindows(view,k,step,padding);
        else source=view;
      }
      state_rows::Window window({b,c,h,w,r},state_fields::Field(field),layout,size_t(first),size_t(count),source);
      std::cout<<"{\"words\":"<<window.geometry.words<<",\"controls\":[";
      for(size_t i=0;i<window.controls.size();++i)std::cout<<(i?",":"")<<window.controls[i];
      std::cout<<"],\"sources\":[";
      for(size_t i=0;i<window.sources.size();++i){
        const auto& source=window.sources[i];
        std::cout<<(i?",":"")<<"["<<source.view.offset<<","<<source.view.bytes<<",[";
        for(size_t j=0;j<source.copies.size();++j){
          const auto& part=source.copies[j];
          std::cout<<(j?",":"")<<"["<<part.source<<","<<part.target<<","<<part.values<<"]";
        }
        std::cout<<"]]";
      }
      const auto target=window.target_view();
      std::cout<<"],\"target\":["<<target.offset<<","<<target.bytes<<"],\"phases\":[";
      const auto phases=window.phases();
      for(size_t i=0;i<phases.size();++i){
        const auto view=window.source_view(phases[i]);
        std::cout<<(i?",":"")<<"[\"parameter_pack_"<<window.key(phases[i])<<"\",\""<<window.args(phases[i])
                 <<"\","<<view.offset<<","<<view.bytes<<"]";
      }
      std::cout<<"]}\n";
    }catch(const std::exception&){std::cout<<"ERROR\n";}
  }
}
'''
        specs=[]
        for b,c,h,w,order in ((2,3,2,3,0),(1,129,1,1,0),(128,128,3,3,1),(1,4,1,10_000_000,0)):
            read=b*(h+2)*(w+2)+11
            spec=StateRows(b,c,h,w,read,0,order,count=1)
            for first in sorted({0,(spec.wp+1)*spec.row_stride//VALUES,max(0,spec.tile_count-32)}):
                for field in range(3):
                    specs.append(replace(spec,first=first,count=min(32,spec.tile_count-first),row_field=field))
        for spec in projected_specs()+phase_specs()+window_specs():
            for first in sorted({0,max(0,spec.tile_count-32)}):
                for field in range(3):
                    specs.append(replace(spec,first=first,count=min(32,spec.tile_count-first),row_field=field))
        arguments=[(s.row_batch,s.row_channels,s.row_height,s.row_width,s.row_read_rows,s.row_field,
                    s.row_state_order,s.first,s.count,s.row_source_values,s.row_source_offset,*s.source_strides,
                    s.row_source_cin,s.row_source_cout,s.row_source_phase_y,s.row_source_phase_x,s.row_source_phase_channels,
                    s.row_source_channels,s.row_source_height,s.row_source_width,s.row_source_kernel,s.row_source_step,s.row_source_padding) for s in specs]
        arguments.extend(values+(0,)*17 for values in ((1,64,2,2,1,0,0,0,1),(1,64,2,2,32,3,0,0,1),
                          (128,64,3,3,4000,0,1,0,1),(1,64,2,2,32,0,0,0,33),
                          (1,64,2,2,(1<<63)-1,0,0,0,1)))
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'recipe.cpp';binary=cpp.with_suffix('');cpp.write_text(fixture)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],input=''.join(' '.join(map(str,values))+'\n' for values in arguments),
                               capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)
        lines=ran.stdout.splitlines()
        self.assertEqual(len(lines),len(arguments))
        for spec,line in zip(specs,lines):
            actual=json.loads(line)
            self.assertEqual(actual['words'],spec.total_words)
            self.assertEqual(actual['controls'],list(struct.unpack('<9216H',spec.headers())))
            self.assertEqual(actual['target'],[spec.target_view.offset,spec.target_view.bytes])
            self.assertEqual(actual['sources'],[[s.view.offset,s.view.bytes,[[p.source,p.target,p.values] for p in s.copies]] for s in spec.gathers])
            phases=[replace(spec,row_phase='init')]+[replace(spec,row_phase='gather',row_window=i) for i in range(len(spec.gathers))]+[spec]
            for actual_phase,phase in zip(actual['phases'],phases):
                self.assertEqual(actual_phase[0],phase.key)
                options=actual_phase[1].split()
                values={key[2:].replace('-','_'):value for key,value in zip(options[::2],options[1::2])}
                rebound=StateRows(**{key:(value if key=='row_phase' else int(value)) for key,value in values.items()})
                self.assertEqual(rebound,phase)
                self.assertEqual(actual_phase[2:],[phase.source_view.offset,phase.source_view.bytes])
            self.assertEqual(len(actual['phases']),len(phases))
        self.assertEqual(lines[len(specs):],['ERROR']*5)

    def test_actual_borrow_checks_roles_views_and_transform_capability(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        native=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
        first=native.index('enum class StateRowsMode')
        record=native[first:native.index('std::optional<StateRowsRead> describe_state_rows_read',first)]
        first=native.index('std::optional<StateRowsOperand> borrow_state_rows_read')
        borrow=native[first:native.index('// These rows are private intermediates',first)]
        fixture=r'''
#include "state_field_reads.h"
#include <cassert>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
namespace at {struct Tensor{bool valid=true;};}
struct Field{state_fields::Field field;state_fields::Order order;};
struct StateRowsOperand{std::shared_ptr<Field> field;std::optional<int>transform;std::optional<state_field_view::View>view;};
std::optional<StateRowsOperand> current;
int getter_calls=0;
std::optional<StateRowsOperand> state_rows_operand(const at::Tensor&){++getter_calls;return current;}
bool tensor_view_matches(const at::Tensor& tensor,const step_graph::Tensor&){return tensor.valid;}
RECORD
BORROW
int main(){
  StateRowsRead read{{},{"test",{"parameter_pack"}},{},StateRowsMode::ConsumerPrologue};
  auto field=std::make_shared<Field>(Field{state_fields::Field::Parameter,state_fields::Flat{}});
  current=StateRowsOperand{field,1};
  assert(borrow_state_rows_read(read,{}));
  read.mode=StateRowsMode::Raw;assert(!borrow_state_rows_read(read,{}));
  current->transform.reset();assert(borrow_state_rows_read(read,{}));
  const auto calls=getter_calls;
  bool rejected=false;try{borrow_state_rows_read(read,{false});}catch(const std::runtime_error&){rejected=true;}
  assert(rejected && getter_calls==calls);
  read.writer=state_field_reads::Produced{0,0,state_fields::Field::FirstMoment,state_fields::Flat{}};
  rejected=false;try{borrow_state_rows_read(read,{});}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  field->field=state_fields::Field::FirstMoment;assert(borrow_state_rows_read(read,{}));
  read.writer->order=state_fields::Native{128,128};
  rejected=false;try{borrow_state_rows_read(read,{});}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  field->order=state_fields::Native{128,128};assert(borrow_state_rows_read(read,{}));
  read.view=state_field_view::View(147456,9,{1,2,1,1},{1152,9,3,1});
  rejected=false;try{borrow_state_rows_read(read,{});}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  current->view=read.view;assert(borrow_state_rows_read(read,{}));
  current->view=state_field_view::View(147456,18,{1,2,1,1},{1152,9,3,1});
  rejected=false;try{borrow_state_rows_read(read,{});}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  current.reset();assert(!borrow_state_rows_read(read,{}));
}
'''.replace('RECORD',record).replace('BORROW',borrow)
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'borrow.cpp';binary=cpp.with_suffix('');cpp.write_text(fixture)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_bad_geometry_and_maps_reject(self):
        spec=StateRows(1,64,2,2,32,0,count=1)
        for changed in ({'row_field':3},{'row_read_rows':1},{'row_state_order':2},{'row_state_order':1},
                        {'row_phase':'unknown'},{'row_window':1},{'count':33},{'first':spec.tile_count}):
            with self.assertRaises(ValueError):replace(spec,**changed)
        projected=projected_specs()[0]
        for changed in ({'row_source_values':24},{'row_source_offset':48},{'row_source_stride0':1<<63},
                        {'row_source_stride1':-1},{'row_source_values':0},
                        {'row_source_cin':128},{'row_source_cout':128}):
            with self.assertRaises((ValueError,OverflowError)):replace(projected,**changed)
        native=projected_specs()[1]
        for changed in ({'row_source_cin':0},{'row_source_values':147455}):
            with self.assertRaises(ValueError):replace(native,**changed)
        for indices in ((None,)*15,(True,)*16,(-1,)*16,(256,)*16):
            with self.assertRaises(ValueError):gather_state_values(indices,256)
        self.assertIsInstance(replace(spec,row_phase='init').phase,Initialize)


if __name__=='__main__':unittest.main()
