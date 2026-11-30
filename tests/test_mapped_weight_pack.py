"""Gather consumer coefficients before quantization, without touching G/M/V."""
from pathlib import Path
import struct
import shutil
import subprocess
import tempfile
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from flat_weight_pack import CHUNK,INPUT_WORDS,STATE_WORDS,ObjectBand,gather_weight_group
from mapped_weight_pack import ChannelGroups,Columns,FourForward,FourReverse,PixelColumns,Stem,WeightMap
from parameter_pack import ParameterPack
from window_taps import tap_table


class MappedWeightPackTest(unittest.TestCase):
    def test_maps_match_independent_original_tap_scatter(self):
        for projection,transpose,kernel in ((Columns(),False,5),(Columns(),True,5),
                (Stem(2,3),False,7),(Stem(2,3),True,7),
                (FourForward(True,True),False,4),(FourReverse(),True,4)):
            matrix=WeightMap(3,17,kernel,transpose,projection)
            expected={}
            first=(-projection.padding)//projection.stride if isinstance(projection,Stem) else 0
            groups=matrix.stem_geometry[1] if isinstance(projection,Stem) else 0
            for co in range(17):
                for ci in range(3):
                    for ky in range(kernel):
                        for kx in range(kernel):
                            index=((co*3+ci)*kernel+ky)*kernel+kx
                            if isinstance(projection,Columns):
                                physical=(ci*kernel+ky)*kernel+kx
                                n,k=(physical,co) if transpose else (co,physical)
                                expected[n,k,0,0]=index
                            elif isinstance(projection,Stem):
                                s,p=projection.stride,projection.padding
                                a,b=(ky-p)%s,(kx-p)%s
                                dy,dx=(ky-p-a)//s,(kx-p-b)//s
                                gy,ty=divmod(dy-first,3)
                                gx,tx=divmod(dx-first,3)
                                physical=(((gy*groups+gx)*s+a)*s+b)*3+ci
                                n,k=(physical,co) if transpose else (co,physical)
                                expected[n,k,8-(ty*3+tx) if transpose else ty*3+tx,0]=index
                            else:
                                if transpose:
                                    a,b=(3-ky)%2,(3-kx)%2
                                    ty,tx=(3-ky-a)//2,(3-kx-b)//2
                                else:
                                    a,b=(ky+1)%2,(kx+1)%2
                                    ty,tx=(ky+1-a)//2,(kx+1-b)//2
                                expected[ci if transpose else co,co if transpose else ci,ty*3+tx,2*a+b]=index
            nv,kv=matrix.matrix_shape
            taps=(0,) if isinstance(projection,Columns) else range(9)
            for phase in range(4 if isinstance(projection,(FourForward,FourReverse)) else 1):
                valid_taps=([y*3+x for y,x in tap_table(0)[2][4]] if transpose else
                            [y*3+x for y,x in tap_table(4)[2][phase+1]]) if isinstance(projection,(FourForward,FourReverse)) else taps
                for n in range(nv+1):
                    for k in range(kv+1):
                        for tap in valid_taps:
                            self.assertEqual(matrix.source_index(n,k,tap,phase),expected.get((n,k,tap,phase)),
                                             (projection,transpose,n,k,tap,phase))

    def test_composite_gaps_and_exact_physical_chunk_count(self):
        for groups,kernel in (((128,64),3),((3,17),1),((1,127),3)):
            cin=sum(groups)
            physical=[]
            first=0
            for count in groups:
                padded=64 if count<=64 else ((count+127)//128)*128
                physical.extend(range(first,first+count))
                physical.extend([None]*(padded-count))
                first+=count
            matrix=WeightMap(cin,17,kernel,False,ChannelGroups(groups))
            self.assertEqual(matrix.matrix_shape,(17,len(physical)))
            self.assertEqual(matrix.chunks,len(physical)//64)
            for co in (0,16):
                for k,ci in enumerate(physical):
                    for tap in (0,4,8):
                        expected=(co*cin+ci)*kernel**2+(tap if kernel==3 else 0) if ci is not None and (kernel==3 or tap==4) else None
                        self.assertEqual(matrix.source_index(co,k,tap),expected)
            per=2 if kernel==1 else 10
            self.assertEqual(matrix.objects().objects_per_block,len(physical)//64*per+4)
        with self.assertRaises(ValueError):
            WeightMap(128,17,3,False,ChannelGroups((1,126)))
        with self.assertRaises(ValueError):
            WeightMap(128,17,3,False,ChannelGroups((1,127)),state_order=1)

    def test_pixel_columns_forward_and_inverse_gradient_coordinates(self):
        for channels,pixels in ((3,6),(65,4),(128,2),(129,3),(64,64)):
            logical=channels*pixels
            padded=((channels+63)//64)*64
            forward=WeightMap(logical,4,1,False,PixelColumns(channels,pixels))
            reverse=WeightMap(logical,4,1,True,PixelColumns(channels,pixels))
            expected={}
            for co in range(4):
                for channel in range(channels):
                    for pixel in range(pixels):
                        original=co*logical+channel*pixels+pixel
                        physical=pixel*padded+channel
                        expected[co,physical]=original
                        self.assertEqual(forward.source_index(co,physical,4),original)
                        self.assertEqual(reverse.source_index(physical,co,4),original)
            for co in range(4):
                for physical in range(padded*pixels):
                    self.assertEqual(forward.source_index(co,physical,4),expected.get((co,physical)))
            with self.assertRaises(ValueError):
                WeightMap(logical+1,4,1,False,PixelColumns(channels,pixels))
            with self.assertRaises(ValueError):
                WeightMap(logical,4,3,False,PixelColumns(channels,pixels))

    def test_native_metadata_matches_compiler_byte_for_byte(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first=native.index('void for_each_value(int64_t cin, int64_t cout, F f)')
        visitor='template<class F>\n'+native[first:native.index('\nbool gradient_matches(',first)]
        source=r'''
#include "parameter_pack_layout.h"
#include <iostream>
#include <cassert>
constexpr auto kChunk=adam_layout::kChunk,kInObj=adam_layout::kInObj;
VISITOR
int main(){
  assert(!pixel_columns::Layout(64,4).same(pixel_columns::Layout(128,2)));
  for(const int64_t channels:{3,65,128,129})for(const int64_t pixels:{1,3,6}){
    pixel_columns::Layout columns(channels,pixels);
    for(int64_t channel=0;channel<channels;++channel)for(int64_t pixel=0;pixel<pixels;++pixel){
      const int64_t original=channel*pixels+pixel;
      const int64_t physical=pixel*pixel_columns::padded_channels(channels)+channel;
      assert(columns.physical_column(original)==physical);
      assert(columns.original_column(physical)==original);
    }
    for(int64_t physical=0;physical<columns.physical_columns();++physical)
      assert(bool(columns.original_column(physical))==(physical%pixel_columns::padded_channels(channels)<channels));
  }
  for_each_value(128,256,[](int64_t base,int64_t lane,int64_t logical){
    assert(parameter_matrix::state_ordinal(128,256,3,logical,parameter_matrix::StateOrder::Tiled)==base/kInObj*1024+lane);
  });
  int64_t ci,co,k,stride,pad,kind,transpose,mode,bias,order;
  std::string parts;
  while(std::cin>>ci>>co>>k>>stride>>pad>>kind>>transpose>>mode>>bias>>order>>parts){
    parameter_matrix::Projection projection=parameter_matrix::Columns{};
    if(kind==1)projection=parameter_matrix::Stem{stride,pad};
    if(kind==2)projection=parameter_matrix::FourForward{bool(mode&2),bool(mode&4)};
    if(kind==3)projection=parameter_matrix::FourReverse{bool(bias)};
    if(kind==5)projection=parameter_matrix::PixelColumns{pixel_columns::Layout(stride,pad)};
    if(kind==4){
      parameter_matrix::ChannelGroups groups;
      std::istringstream input(parts);std::string part;
      while(std::getline(input,part,'x'))groups.channels.push_back(std::stoll(part));
      projection=std::move(groups);
    }
    const auto layout=parameter_pack::layout({ci,co,k},bool(transpose),10,mode,{1,2,2,4},projection,
                                            parameter_matrix::StateOrder(order));
    assert(layout.phase_views()==(kind==3?4:1));
    if(kind==2)assert(!parameter_matrix::transposed(projection,true));
    if(kind==3){
      assert(parameter_matrix::transposed(projection,false));
      for(int phase=0;phase<4;++phase)
        assert(layout.phase_offset(phase,{1,2,2,4})==size_t(phase*(window_inputs::padded_channels(co)/64*5+bias))*9216);
    }
    const std::array<uint64_t,6> sizes{uint64_t(layout.objects),uint64_t(layout.blocks),uint64_t(layout.tiles),
        uint64_t(layout.packed_offset),uint64_t(layout.result_bytes),uint64_t(layout.headers_bytes)};
    std::cout.write(reinterpret_cast<const char*>(sizes.data()),sizeof(sizes));
    std::vector<uint8_t> headers(layout.headers_bytes);
    for(int64_t i=0;i<(layout.tiles+31)/32*32;++i)layout.write_control(headers.data()+size_t(i)*layout.control_bytes(),i);
    std::cout.write(reinterpret_cast<const char*>(headers.data()),headers.size());
    const auto key=layout.key(0,1);const uint64_t length=key.size();
    std::cout.write(reinterpret_cast<const char*>(&length),sizeof(length));
    std::cout.write(key.data(),key.size());
  }
}
'''.replace('VISITOR',visitor)
        cases=[(ci,co,k,s,p,stem,t,0,0) for ci,co,k,s,p,stem in ((17,4,5,1,0,0),(3,17,7,2,3,1)) for t in (0,1)]
        cases += [(64,17,4,1,0,2,0,mode,0) for mode in (3,7)]
        cases += [(17,64,4,1,0,3,1,1,bias) for bias in (0,1)]
        cases=[(*case,0,'-') for case in cases]
        cases += [(192,17,3,1,0,4,0,0,0,0,'128x64'),(20,17,1,1,0,4,0,0,0,0,'3x17'),
                  (128,128,3,1,0,4,0,0,0,1,'1x127')]
        cases += [(channels*pixels,4,1,channels,pixels,5,t,0,0,0,'-')
                  for channels,pixels in ((3,6),(65,4),(128,2),(129,3),(64,64)) for t in (0,1)]
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'mapped.cpp',Path(directory)/'mapped'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                                  '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],input=''.join(' '.join(map(str,case))+'\n' for case in cases).encode(),capture_output=True)
            self.assertEqual(ran.returncode,0,ran.stderr.decode())
        offset=0
        for ci,co,k,s,p,kind,t,mode,bias,order,parts in cases:
            options=dict(cin=ci,cout=co,kernel=k,stride=1 if kind==5 else s,padding=0 if kind==5 else p,transpose=t,
                         projection=('columns','stem','four','four','channels','pixels')[kind],objects=1,stride2=mode,reverse_bias=bias,
                         state_order=order,part_channels=parts if kind==4 else '',
                         pixel_channels=s if kind==5 else 0,pixels=p if kind==5 else 0)
            spec=ParameterPack(**options,count=1)
            sizes=struct.unpack_from('<6Q',ran.stdout,offset)
            offset+=48
            expected=[spec.object_layout().objects_per_block,spec.object_layout().blocks,spec.tile_count,
                      spec.packed_offset,spec.result_bytes,((spec.tile_count+31)//32)*32*320]
            self.assertEqual(list(sizes),expected)
            controls=b''.join(ParameterPack(**options,first=first,count=min(32,spec.tile_count-first)).headers()
                              for first in range(0,spec.tile_count,32))
            self.assertEqual(ran.stdout[offset:offset+len(controls)],controls)
            offset+=len(controls)
            length=struct.unpack_from('<Q',ran.stdout,offset)[0]
            offset+=8
            self.assertEqual(ran.stdout[offset:offset+length].decode(),spec.key.removeprefix('parameter_pack_'))
            offset+=length
        self.assertEqual(offset,len(ran.stdout))

    def test_topology_key_retains_rebuild_arguments_only_after_success(self):
        import ast
        import inspect
        import json
        from types import SimpleNamespace
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'xdna_train/_designs/program_streams.py').read_text())
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
                   node.name in ('bind_stream_options','build_catalogue_stream')]
        options=dict(cin=20,cout=17,kernel=1,projection='channels',part_channels='3x17',objects=1,count=1)
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)
            namespace=dict(Path=Path,inspect=inspect,
                create_program_stream=lambda request,family,value:SimpleNamespace(key=ParameterPack(**value).key),
                _build_catalogue_program=lambda *args,**kwargs:(directory,SimpleNamespace(identity='test')))
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<actual stream publisher>','exec'),namespace)
            built,key,_=namespace['build_catalogue_stream'](directory,None,'parameter_pack',options)
            record=directory/(key+'.arguments.json')
            value=json.loads(record.read_text())
            self.assertEqual(value['family'],'parameter_pack')
            self.assertEqual(ParameterPack(**value['options']).key,key)
            self.assertEqual(value['options']['part_channels'],'3x17')
            self.assertEqual(list(directory.glob('.parameter.args.*')),[])
            record.unlink()
            def fail(*args,**kwargs):
                raise RuntimeError('lowering failed')
            namespace['_build_catalogue_program']=fail
            with self.assertRaisesRegex(RuntimeError,'lowering failed'):
                namespace['build_catalogue_stream'](directory,None,'parameter_pack',options)
            self.assertEqual(list(directory.iterdir()),[])

    def test_source_lines_preserve_group_order_across_interleaved_gaps(self):
        indices=tuple(None if i%9==0 else (1009+i*17)%3071 for i in range(128))
        tile=gather_weight_group(indices,3071,ObjectBand(1,0,0,0,144))
        frame=[-2]*INPUT_WORDS
        state=[-1]*(3*STATE_WORDS)
        for value in range(3071):
            chunk,lane=divmod(value,CHUNK)
            state[chunk*STATE_WORDS+2*CHUNK+lane]=value
        for part in tile.inputs:
            self.assertEqual((part.source%16,part.target%16,part.values%16),(0,0,0))
            self.assertGreaterEqual(part.target,160)
            self.assertLessEqual(part.target+part.values,INPUT_WORDS)
            self.assertGreaterEqual(part.source%STATE_WORDS,2*CHUNK)
            self.assertLessEqual(part.source%STATE_WORDS+part.values,3*CHUNK)
            frame[part.target:part.target+part.values]=state[part.source:part.source+part.values]
        self.assertEqual(len(tile.control()),320)
        decoded=struct.unpack('<128H',tile.control()[64:])
        self.assertEqual(tuple(None if value==0xffff else frame[160+value] for value in decoded),indices)
        for bad in ([-1]*128,[3071]*128,[True]*128,[0]*127):
            with self.assertRaises(ValueError):
                gather_weight_group(bad,3071,ObjectBand(1,0,0,0,144))

    def test_windows_use_real_consumer_slots_and_zero_inactive_cores(self):
        for projection,kernel,transpose,phase in (('columns',5,0,0),('stem',7,0,0),('four',4,0,7),('four',4,1,1)):
            options=dict(cin=3,cout=17,kernel=kernel,transpose=transpose,objects=1,projection=projection,
                         stride=2 if projection=='stem' else 1,padding=3 if projection=='stem' else 0,stride2=phase)
            initial=ParameterPack(**options,count=1)
            covered=0
            for first in range(0,initial.tile_count,32):
                spec=ParameterPack(**options,first=first,count=min(32,initial.tile_count-first))
                tiles=spec.tiles
                self.assertEqual(len(spec.headers()),32*320)
                self.assertEqual(spec.output_bytes,144)
                layout=spec.object_layout()
                seen=set()
                for tile in tiles:
                    for band in tile.records:
                        at=layout.band_offset(band)
                        self.assertEqual(at%4,0)
                        self.assertLessEqual(at+band.length,layout.bytes)
                        self.assertNotIn(at,seen)
                        seen.add(at)
                for i in range(len(tiles),32):
                    self.assertEqual(struct.unpack('<128H',spec.headers()[i*320+64:(i+1)*320]),(0xffff,)*128)
                covered+=len(tiles)
            self.assertEqual(covered,initial.tile_count)


if __name__=='__main__':
    unittest.main()
