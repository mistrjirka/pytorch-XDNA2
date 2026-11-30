"""Raw projection addresses, paired gathers and integer narrowing, without NPU."""
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch
import json
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from raw_gradient import RawSource,RawRows,PASS_VALUES,narrow_bits
from dw_flat_output import FlatOutput
from state_rows import StateRows

S2=((0,1),(1,1),(2,0),(2,1),(3,0),(3,1))
CASES=((0,3,5,0,0,0),(1,64,5,0,0,0),(2,3,5,0,0,0),(3,3,5,5,0,0),
       (4,2,5,5,0,0),(5,1,5,7,2,3),(6,6,5,3,2,0),(0,129,130,0,0,0))


def root_descriptor(case):
    kind,ci,co,a,b,c=case
    effective=(ci*4 if kind==1 else a*4 if kind==3 else ci*a*a if kind==4 else 64 if kind==5 else
               ((a+63)//64*64)*b if kind==6 else ci)
    chunks=(effective+63)//64
    count=(chunks//4 if kind==1 else (chunks+1)//2)*((co+127)//128)
    groups=[];refs=[]
    for ip in range(chunks//4 if kind==1 else (chunks+1)//2):
        columns=[]
        for col in range(6):
            phase,row=S2[col] if kind==1 else (0,col%3)
            columns.extend(((phase*(chunks//4)+ip)*64 if kind==1 else (2*ip+col//3)*64,row))
        groups.append(columns)
        for op in range((co+127)//128):refs.extend((op*128,len(groups)-1))
    parts=[kind,ci,co,a,b,c,effective,count*PASS_VALUES*4,len(groups),count]
    return ','.join(map(str,parts+[p for group in groups for p in group]+refs))


def drain_oracle(case):
    kind,ci,co,a,b,c=case
    root=RawSource(root_descriptor(case))
    spec=FlatOutput(ci*a*a,co,1) if kind==4 else FlatOutput(ci,co,root.kernel,
         phase_stride=a if kind==3 else 0,stem_stride=b if kind==5 else 0,stem_padding=c if kind==5 else 0,
         pixel_channels=a if kind==6 else 0,pixels=b if kind==6 else 0)
    chunks=(root.parts[6]+63)//64;outputs=(co+127)//128
    result={}
    for ip in range(chunks//4 if kind==1 else (chunks+1)//2):
        for op in range(outputs):
            for drain in spec.drains(chunks=chunks,cochunks=(co+63)//64,ci_pass=ip,co_pass=op,
                                     chunk=1024,object_words=2560,s2=int(kind==1),s2_columns=S2):
                physical=[(ip*outputs+op)*PASS_VALUES+drain.column*4*6144+drain.offset//4+o+block*256+lane*8
                          for o in range(drain.dimensions[0][0]) for block in range(drain.dimensions[1][0])
                          for lane in range(drain.dimensions[2][0])]
                logical=[(sink.offset+j*sink.stride)//2560*1024+(sink.offset+j*sink.stride)%2560
                         for sink in drain.sinks for j in range(sink.values)]
                for dest,source in zip(logical,physical,strict=True):
                    # ColumnFlat's expanded center matrix is the original
                    # [ci,k,k] order, so its flat logical index is unchanged.
                    if dest in result:raise AssertionError('duplicate oracle writer')
                    result[dest]=source*2
    return result


class RawGradientRowsTest(unittest.TestCase):
    def test_actual_projection_controls_and_full_arguments(self):
        code=r'''
#include "raw_gradient_layout.h"
#include <iostream>
#include <iomanip>
#include <cassert>
int main(int argc,char** argv){
 int kind=std::stoi(argv[1]),ci=std::stoi(argv[2]),co=std::stoi(argv[3]);
 int a=std::stoi(argv[4]),b=std::stoi(argv[5]),c=std::stoi(argv[6]);
 dw_stream::FlatProjection projection=dw_stream::NativeFlat{};
 if(kind==1)projection=dw_stream::PhaseFlat{};
 if(kind==2)projection=dw_stream::CenterFlat{};
 if(kind==3)projection=dw_stream::FourTapFlat{a};
 if(kind==4)projection=dw_stream::ColumnFlat{a};
 if(kind==5)projection=dw_stream::StemFlat{a,b,c};
 if(kind==6)projection=dw_stream::PixelFlat{pixel_columns::Layout(a,b)};
 dw_stream::FlatGradient gradient{ci,co,projection};
 int effective=kind==1?ci*4:kind==3?a*4:kind==4?ci*a*a:kind==5?64:kind==6?((a+63)/64*64)*b:ci;
 dw_stream::Plan plan;plan.cin=effective;plan.real_cin=ci;plan.cout=co;plan.chunks=(effective+63)/64;plan.cochunks=(co+63)/64;plan.stride2=kind==1;
 const int input_passes=kind==1?plan.chunks/4:(plan.chunks+1)/2,output_passes=(co+127)/128;
 std::vector<dw_output_layout::Pass> passes;
 constexpr int s2[6][2]={{0,1},{1,1},{2,0},{2,1},{3,0},{3,1}};
 for(int ip=0;ip<input_passes;++ip)for(int op=0;op<output_passes;++op){
   std::array<dw_output_layout::Column,6> columns;
   for(int col=0;col<6;++col)columns[col]={kind==1?(s2[col][0]*(plan.chunks/4)+ip)*64:(2*ip+col/3)*64,kind==1?s2[col][1]:col%3};
   passes.emplace_back(effective,co,op*128,columns);
 }
 raw_gradient_layout::Source source{gradient,plan,passes,passes.size()*dw_output_layout::pass_values*4};
 bool rejected=false;
 try{raw_gradient_layout::Source bad{gradient,plan,passes,source.bytes()-4};}catch(const std::invalid_argument&){rejected=true;}
 assert(rejected);
 if(passes.size()>1){
   auto duplicate=passes;duplicate.back()=duplicate.front();rejected=false;
   try{raw_gradient_layout::Source bad{gradient,plan,duplicate,source.bytes()};}catch(const std::invalid_argument&){rejected=true;}
   assert(rejected);
 }
 std::cout<<source.descriptor()<<"\n";
 const bool large=source.values>1000000;
 if(large)std::cout<<source.word(0)<<" "<<source.word(source.values-1);
 else for(int64_t i=0;i<source.values;++i)std::cout<<source.word(i)<<" ";std::cout<<"\n";
 const int64_t k=gradient.kernel();
 state_rows::Geometry geometry{large?1:co,large?1:ci,large?2:k,large?128:k,large?520:co*(k+2)*(k+2)};
 std::optional<state_field_view::View> read;
 if(large)read.emplace(source.values,0,std::vector<int64_t>{2,128},std::vector<int64_t>{source.values-1,0});
 raw_gradient_layout::Window window{source,read,geometry,large?48u:0u,std::min<size_t>(32,geometry.tiles())};
 for(const auto& phase:window.phases())std::cout<<window.key(phase)<<"\n"<<window.args(phase)<<"\n";
 std::cout<<"HEADERS\n";
 const auto* bits=reinterpret_cast<const uint8_t*>(window.controls.data());
 for(size_t i=0;i<window.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bits[i]);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'raw.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            for case in (*CASES,(6,4096,2048,64,64,0)):
                ran=subprocess.run([str(binary),*map(str,case)],capture_output=True,text=True)
                self.assertEqual(ran.returncode,0,(case,ran.stderr))
                output=ran.stdout.splitlines()
                root=RawSource(root_descriptor(case));self.assertEqual(output.pop(0),root.descriptor)
                words=list(map(int,output.pop(0).split()))
                if root.values>1000000:
                    first=2*(4*6144+(((1*8+0)*4+0)*8+0)*8+0)
                    last=2*(511*PASS_VALUES+(4*4+3)*6144+(((1*8+7)*4+3)*8+7)*8+7)
                    self.assertEqual(words,[first,last])
                    self.assertEqual(words,[root.word(0),root.word(root.values-1)])
                    spec=RawRows(root.descriptor,1,1,2,128,520,first=48,count=32,
                                 gradient_read_view='r2,0,2,128,8388607,0')
                    self.assertEqual(len(spec.gathers),2)
                else:
                    expected=drain_oracle(case)
                    self.assertEqual(len(expected),root.values)
                    self.assertEqual(words,[expected[i] for i in range(root.values)])
                    self.assertEqual(words,[root.word(i) for i in range(root.values)])
                    _,ci,co,*_=case;k=root.kernel;rows=co*(k+2)*(k+2)
                    image=StateRows(co,ci,k,k,rows,0,count=1)
                    spec=RawRows(root.descriptor,co,ci,k,k,rows,count=min(32,image.tile_count))
                phases=[('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]
                for phase,index in phases:
                    current=RawRows(**(asdict(spec)|{'raw_row_phase':phase,'raw_row_window':index}))
                    self.assertEqual('parameter_pack_'+output.pop(0),current.key)
                    flags=shlex.split(output.pop(0));options=dict(zip(flags[::2],flags[1::2]))
                    self.assertEqual(options['--raw-row-source'],root.descriptor)
                    self.assertLessEqual(len((current.key+'.arguments.json').encode()),255)
                    for window in current.gathers:self.assertLessEqual(window.view.bytes,1<<28)
                self.assertEqual(output.pop(0),'HEADERS');self.assertEqual(bytes.fromhex(output.pop(0)),spec.headers())

    def test_integer_kernel_matches_installed_c10(self):
        import torch
        kernel=(ROOT/'xdna_train/_designs/pack_flat_kernel.cc').read_text()
        branch=kernel[kernel.index('  if (h[14] == 4) {'):kernel.index('  if (h[14] == 3) {')]
        code=r'''
#include "fp32_bf16_bits.h"
#include <c10/util/BFloat16.h>
#include <cstring>
#include <cassert>
using bfloat16=uint16_t;
void actual(const bfloat16* in,bfloat16* out){const int32_t* h=reinterpret_cast<const int32_t*>(in);
BRANCH
}
int main(){
 alignas(64) uint16_t frame[5120]{},output[256]{};frame[28]=4;
 const uint32_t lows[]={0,1,0x7fff,0x8000,0x8001,0xffff,0x1234,0x5678};
 for(uint32_t hi=0;hi<65536;hi+=256)for(uint32_t lo:lows){
   for(uint32_t i=0;i<256;++i){
     const uint32_t bits=((hi+i)<<16)|lo;frame[32+i]=uint16_t(2*i);
     frame[288+2*i]=uint16_t(bits);frame[288+2*i+1]=uint16_t(bits>>16);
   }
   actual(frame,output);
   for(uint32_t i=0;i<256;++i){
     const uint32_t bits=((hi+i)<<16)|lo;float value;std::memcpy(&value,&bits,4);
     assert(output[i]==c10::BFloat16(value).x);
   }
 }
 frame[32]=0xffff;actual(frame,output);assert(output[0]==0);
}
'''.replace('BRANCH',branch)
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'narrow.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O2','-I'+str(ROOT/'xdna_train/_designs'),
                                  '-I'+str(Path(torch.__file__).parent/'include'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            subprocess.run([str(binary)],check=True,capture_output=True)
        for bits,expected in ((0,0),(0x80000000,0x8000),(0x7fffffff,0x7fc0),(0xff800001,0x7fc0),
                              (0x80008000,0x8000),(0x00018000,2),(0x7f7fffff,0x7f80)):
            self.assertEqual(narrow_bits(bits),expected)

    def test_private_view_bounds_windows_and_sidecar(self):
        import program_streams
        descriptor=root_descriptor((6,4096,2048,64,64,0))
        # A small broadcast read addresses far-separated original output rows
        # of a real >256MiB producer, without allocating its FP32 payload.
        read='r2,0,2,128,8388607,0'
        spec=RawRows(descriptor,1,1,2,128,4*130,first=48,count=32,gradient_read_view=read)
        self.assertGreater(spec.source_bytes,1<<28)
        self.assertLess(len(descriptor.encode()),131072)
        self.assertLessEqual(len(spec.root.writers),6*spec.root.parts[9])
        self.assertEqual(len(spec.gathers),2)
        self.assertGreater(spec.gathers[-1].view.offset,1<<28)
        bad=list(spec.root.parts);at=10+12*bad[8];bad[at+2]=bad[at]
        with self.assertRaises(ValueError):RawSource(','.join(map(str,bad)))
        for window in spec.gathers:self.assertLessEqual(window.view.bytes,1<<28)
        with tempfile.TemporaryDirectory() as directory:
            request=SimpleNamespace(engine_for=lambda family:SimpleNamespace(name='parameter_pack'))
            with patch.object(program_streams,'_build_catalogue_program',return_value=(Path(directory),None)):
                program_streams.build_catalogue_stream(directory,request,'parameter_pack',asdict(spec))
            payload=json.loads((Path(directory)/(spec.key+'.arguments.json')).read_text())
            rebuilt=RawRows(**payload['options'])
            self.assertEqual(rebuilt.key,spec.key);self.assertEqual(rebuilt.headers(),spec.headers())
        for read in ('r0,8388608','r1,0,2,8388608'):
            with self.assertRaises(ValueError):RawRows(descriptor,1,1,1,1,9,count=1,gradient_read_view=read)
        for bad in ('',descriptor+',0',descriptor.replace(',4096,2048,',',4095,2048,',1)):
            with self.assertRaises(ValueError):RawSource(bad)


if __name__=='__main__':unittest.main()
