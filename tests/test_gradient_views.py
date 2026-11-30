"""Bounded gradient reads retain root layout, native target order and legacy keys."""
from pathlib import Path
import shlex
import json
from dataclasses import asdict
from unittest.mock import patch
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from field_gradient import FieldGradient
from row_gradient import RowGradient
from mapped_weight_pack import state_ordinal
from state_rows import FieldView


class GradientViewsTest(unittest.TestCase):
    def test_actual_shared_read_windows_and_root_addresses(self):
        code=r'''
#include "field_gradient_layout.h"
#include "row_gradient_layout.h"
#include <iomanip>
#include <iostream>
template<class Root>void dump(Root root,const state_field_view::View& read,state_fields::Order order,size_t first,size_t count){
 bf16_gradient::Window<bf16_gradient::ReadSource<Root>> w{{root,read},order,first,count};
 for(const auto& p:w.phases())std::cout<<w.key(p)<<"\n"<<w.args(p)<<"\n";
 std::cout<<"HEADERS\n";const auto* b=reinterpret_cast<const uint8_t*>(w.controls.data());
 for(size_t i=0;i<w.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b[i]);
 std::cout<<std::dec<<"\n";
 for(size_t i=0;i<read.values && i<3;++i)std::cout<<w.source.word(i)<<"\n";
}
int main(int argc,char** argv){
 const int which=std::stoi(argv[1]);
 if(which==0)dump(field_gradient_layout::Source{160,state_fields::Field(1),state_fields::Flat{}},
   {160,21,{2,2,2,2},{80,20,10,2}},state_fields::Flat{},0,1);
 if(which==1)dump(field_gradient_layout::Source{294912,state_fields::Field(2),state_fields::Native{256,128}},
   {294912,567,{128,128,3,3},{2304,9,3,1}},state_fields::Native{128,128},544,32);
 if(which==2)dump(row_gradient_layout::Source{{2,195,3,5},{1,7,70,128,9984,0,1024,39936}},
   {5850,1905,{2,2,3,3},{2925,15,5,2}},state_fields::Flat{},0,1);
 if(which==3)dump(field_gradient_layout::Source{160,state_fields::Field(0),state_fields::Flat{}},
   {160,21,{2,2,2,2},{80,0,10,2}},state_fields::Flat{},0,1);
 if(which==4)dump(field_gradient_layout::Source{160,state_fields::Field(0),state_fields::Flat{}},
   {160,7,{3},{2}},state_fields::Flat{},0,1);
 if(which==5)dump(field_gradient_layout::Source{160,state_fields::Field(1),state_fields::Flat{}},
   {160,7,{2,3},{9,2}},state_fields::Flat{},0,1);
 if(which==6)dump(field_gradient_layout::Source{160,state_fields::Field(2),state_fields::Flat{}},
   {160,7,{2,2,3},{30,9,2}},state_fields::Flat{},0,1);
 if(which==7)dump(field_gradient_layout::Source{160,state_fields::Field(0),state_fields::Flat{}},
   {160,7,{2,1,2,1,3},{30,0,9,0,2}},state_fields::Flat{},0,1);
 if(which==8)dump(row_gradient_layout::Source{{2,195,3,5},{1,7,70,128,9984,0,1024,39936}},
   {5850,1905,{2,1,2,1,3,3},{2925,0,15,0,5,2}},state_fields::Flat{},0,1);
 if(which==9)dump(field_gradient_layout::Source{160,state_fields::Field(2),state_fields::Flat{}},
   {160,159,{},{}},state_fields::Flat{},0,1);
 if(which==10)dump(field_gradient_layout::Source{294912,state_fields::Field(2),state_fields::Native{256,128}},
   {294912,567,{2,2,3},{2304,9,1}},state_fields::Flat{},0,1);
 if(which==11)dump(field_gradient_layout::Source{2,state_fields::Field(0),state_fields::Flat{}},
   {2,1,std::vector<int64_t>(64,1),std::vector<int64_t>(64,0)},state_fields::Flat{},0,1);
 if(which==12){
   std::vector<int64_t> shape(64,2),strides(64);shape[0]=shape[1]=1;
   for(size_t i=2;i<64;++i)strides[i]=i%2;
   dump(field_gradient_layout::Source{64,state_fields::Field(1),state_fields::Flat{}},
     {64,1,shape,strides},state_fields::Flat{},0,1);
 }
 if(which==13)dump(row_gradient_layout::Source{{2,195,3,5},{1,7,70,128,9984,0,1024,39936}},
   {5850,1905,std::vector<int64_t>(64,1),std::vector<int64_t>(64,0)},state_fields::Flat{},0,1);
 if(which==99){try{bf16_gradient::ReadSource<field_gradient_layout::Source> bad{{160,state_fields::Field(0),state_fields::Flat{}},
    state_field_view::View{320,0,{1,1,1,2},{2,2,2,1}}};}catch(const std::invalid_argument&){return 0;}return 2;}
}
'''
        specs=[FieldGradient(160,1,count=1,gradient_read_view='21,2,2,2,2,80,20,10,2'),
               FieldGradient(294912,2,256,128,128,128,544,32,gradient_read_view='567,128,128,3,3,2304,9,3,1'),
               RowGradient(2,195,3,5,70,128,9984,1024,39936,count=1,gradient_read_view='1905,2,2,3,3,2925,15,5,2'),
               FieldGradient(160,0,count=1,gradient_read_view='21,2,2,2,2,80,0,10,2'),
               FieldGradient(160,0,count=1,gradient_read_view='r1,7,3,2'),
               FieldGradient(160,1,count=1,gradient_read_view='r2,7,2,3,9,2'),
               FieldGradient(160,2,count=1,gradient_read_view='r3,7,2,2,3,30,9,2'),
               FieldGradient(160,0,count=1,gradient_read_view='r5,7,2,1,2,1,3,30,0,9,0,2'),
               RowGradient(2,195,3,5,70,128,9984,1024,39936,count=1,gradient_read_view='r6,1905,2,1,2,1,3,3,2925,0,15,0,5,2'),
               FieldGradient(160,2,count=1,gradient_read_view='r0,159'),
               FieldGradient(294912,2,256,128,count=1,gradient_read_view='r3,567,2,2,3,2304,9,1'),
               FieldGradient(2,0,count=1,gradient_read_view='r64,1,'+','.join(map(str,[1]*64+[0]*64))),
               FieldGradient(64,1,count=1,gradient_read_view='r64,1,'+
                             ','.join(map(str,[1,1]+[2]*62+[0,0]+[i%2 for i in range(2,64)]))),
               RowGradient(2,195,3,5,70,128,9984,1024,39936,count=1,
                           gradient_read_view='r64,1905,'+','.join(map(str,[1]*64+[0]*64)))]
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'read.cpp',Path(directory)/'read'
            cpp.write_text(code)
            compiled=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            for which,spec in enumerate(specs):
                lines=subprocess.run([str(binary),str(which)],check=True,capture_output=True,text=True).stdout.splitlines()
                phases=[('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]
                for phase,index in phases:
                    key=spec.key.rsplit('_',1)[0]+f'_{phase}{index}'
                    self.assertEqual('parameter_pack_'+lines.pop(0),key)
                    for suffix in ('.bin','.arguments.json'):
                        self.assertLessEqual(len((key+suffix).encode('ascii')),255)
                    flags=shlex.split(lines.pop(0));arguments=dict(zip(flags[::2],flags[1::2]))
                    self.assertEqual(arguments['--gradient-read-view'],spec.gradient_read_view)
                self.assertEqual(lines.pop(0),'HEADERS');self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers())
                self.assertEqual(list(map(int,lines)),[spec.source_word(spec.read_view.storage_index(i)) for i in range(min(3,spec.values))])
                forward={state_ordinal(j,spec.native_cin,spec.native_cout,True):j for j in range(spec.values)} if spec.native_cin else None
                for i,tile in enumerate(spec.tiles):
                    physical={part.target+j:part.source+j for part in tile.inputs for j in range(part.values)}
                    for lane,index in enumerate(tile.indices):
                        ordinal=(spec.first+i)*256+lane
                        if ordinal>=spec.values:self.assertEqual(index,0xffff);continue
                        logical=ordinal
                        if spec.native_cin:
                            # Independent forward permutation: find the logical
                            # coordinate for this target ordinal, not its inverse.
                            logical=forward[ordinal]
                        coordinate=[]
                        for size in reversed(spec.read_view.sizes):logical,part=divmod(logical,size);coordinate.append(part)
                        root=spec.read_view.offset+sum(j*s for j,s in zip(reversed(coordinate),spec.read_view.strides))
                        if which in (2,8,13):
                            batch,part=divmod(root,195*15);channel,pixel=divmod(part,15);y,x=divmod(pixel,5)
                            expected=1024+(channel//128)*9984+((batch*5+y)*7+x)*128+channel%128
                        else:
                            root=state_ordinal(root,256,128,True) if which in (1,10) else root
                            expected=root//1024*5120+(2+spec.gradient_field_role)*1024+root%1024
                        self.assertEqual(physical[288+index],expected)
            subprocess.run([str(binary),'99'],check=True,capture_output=True,text=True)
        for read in ('0,1,1,1,2,1,1,1', '-1,1,1,1,2,1,1,1,1','159,1,1,1,2,1,1,1,1','0,1,1,1,2,1,1,1,-1',
                     'r0,160','r1,0,2','r2,0,2,1,1','r1,0,0,1','r1,0,3,9223372036854775807',
                     'r2,0,9223372036854775807,2,0,0','r1,0,1,-1','r-1,0','r0,0,1'):
            with self.assertRaises(ValueError):FieldGradient(160,0,count=1,gradient_read_view=read)

    def test_compact_key_full_argument_sidecar(self):
        import program_streams
        specs=[FieldGradient(2,0,count=1,gradient_read_view='r64,1,'+','.join(map(str,[1]*64+[0]*64))),
               RowGradient(2,195,3,5,70,128,9984,1024,39936,count=1,
                           gradient_read_view='r64,1905,'+','.join(map(str,[1]*64+[0]*64)))]
        with tempfile.TemporaryDirectory() as directory:
            for spec in specs:
                with patch.object(program_streams,'create_program_stream',return_value=SimpleNamespace(key=spec.key)), \
                     patch.object(program_streams,'_build_catalogue_program',return_value=(Path(directory),None)):
                    _,key,_=program_streams.build_catalogue_stream(directory,None,'parameter_pack',asdict(spec))
                path=Path(directory)/(key+'.arguments.json')
                self.assertLessEqual(len(path.name.encode('ascii')),255)
                payload=json.loads(path.read_text())
                self.assertEqual(payload,{'family':'parameter_pack','options':asdict(spec)})
                rebuilt=type(spec)(**payload['options'])
                self.assertEqual(rebuilt.key,spec.key)
                self.assertEqual(rebuilt.headers(),spec.headers())
                self.assertEqual(len(rebuilt.read_view.sizes),64)
                # Full rank survives; equal values cannot invent native shape.
                self.assertEqual(rebuilt.read_view.sizes,spec.read_view.sizes)

    def test_rank_bounds_native_guard_and_legacy_identity(self):
        for shape,strides in (((2,3),(1,)),((0,),(0,)),((1,),(-1,)),((3,),((1<<63)-1,))):
            with self.assertRaises(ValueError):FieldView(160,0,shape,strides)
        with self.assertRaises(ValueError):FieldView((1<<63)-1,0,(),())
        with self.assertRaises(ValueError):FieldView(1,1,(),())
        scalar=FieldView(1,0,(),())
        self.assertEqual((scalar.values,scalar.storage_index(0)),(1,0))
        with self.assertRaises(ValueError):scalar.storage_index(1)
        # Same value count is not sufficient authority for a native target.
        with self.assertRaises(ValueError):
            FieldGradient(147456,0,gradient_field_native_cin=128,gradient_field_native_cout=128,
                          gradient_read_view='r1,0,147456,1')
        with self.assertRaises(ValueError):
            FieldGradient(147456,0,gradient_field_native_cin=128,gradient_field_native_cout=128,
                          gradient_read_view='r64,0,'+','.join(map(str,[128,128,3,3]+[1]*60+
                                                                        [1152,9,3,1]+[0]*60)))
        legacy=FieldGradient(160,0,count=1,gradient_read_view='21,2,2,2,2,80,0,10,2')
        explicit=FieldGradient(160,0,count=1,gradient_read_view='r4,21,2,2,2,2,80,0,10,2')
        self.assertEqual(legacy.key,explicit.key)
        self.assertEqual(legacy.headers(),explicit.headers())


if __name__=='__main__':unittest.main()
