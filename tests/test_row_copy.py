"""Physical-row DMA contracts; no backend imports or source-value host bridge."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import ast
import inspect
import json
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from row_copy import RowCopy, emit_row_copy
from mapped_weight_pack import compact_key
from cpp_program_catalogue import catalogue_setup
from program_catalogue import IMAGE_ENGINES, catalogue
from run_row_copy_hw import cases as probe_cases, expected_words


class RowCopyTest(unittest.TestCase):
    def test_actual_runtime_lowering_keys_survive_catalogue_lookup(self):
        pool=(ROOT/'xdna_train/_native/tiled_pool_execution.inc').read_text()
        begin=pool.index('  void lower() {');lower=pool[begin:pool.index('  bool load_programs()',begin)]
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin=native.index('    row_streams.push_back({"copy",',native.index('  for(const auto& operand:preparation->rows)'))
        dw_append=native[begin:native.index('\n',begin)]
        chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
        begin=chain.index('void add_stream(StreamList& list,');add_stream=chain[begin:chain.index('// DDR_PATCH',begin)]
        code=r'''
#include "row_copy.h"
#include "window_stream.h"
#include <cassert>
#include <iostream>
#include <memory>
using StreamList=program_stream::StreamList;
using WindowStream=window_stream::Descriptor;
struct R {static constexpr int64_t kGroupOutRows=2048;};
constexpr uint64_t kRegion=uint64_t(1)<<28;
struct SourceRegionOverflow:std::runtime_error{using std::runtime_error::runtime_error;};
''' +add_stream+r'''
struct PoolLower {
 struct Tile {row_copy::Plan gather,values,indices;window_stream::Descriptor pool;};
 std::vector<Tile>tiles;StreamList stream;
''' +lower+r'''
};
int main(){auto& c=program_stream::catalogue();
''' +catalogue_setup(catalogue())+r'''
 row_copy::Plan gather{128,128,{}},values{128,128,{}},indices{128,128,{}};
 gather.add(0,4,4,2,8,4);values.add(4,8,4,2,8,4);indices.add(8,12,4,2,8,4);
 window_stream::Descriptor pool;pool.groups=1;pool.wp=66;pool.chunks=1;pool.in_cin=64;pool.pool=4;
 PoolLower actual;actual.tiles.push_back({gather,values,indices,pool});actual.lower();
 assert(actual.stream.size()==4);
 StreamList row_streams;std::vector<std::shared_ptr<int>>row_owners;
 struct Operand {row_copy::Plan copy;std::shared_ptr<int>program;};
 const Operand operand{gather,std::make_shared<int>(7)};
''' +dw_append+r'''
 assert(row_streams.size()==1 && row_owners.size()==1 && row_owners[0]==operand.program);
 actual.stream.insert(actual.stream.end(),row_streams.begin(),row_streams.end());
 for(const auto& stream:actual.stream){
  // Deliberately use the ACTUAL lower()/append result unchanged. Wrapping
  // a bare key here would mask the runtime ABI regression.
  const auto physical=c.compiler_key(stream);
  std::cout<<"{\"family\":"<<program_stream::quote_json(stream.family)<<",\"key\":"<<program_stream::quote_json(stream.key)
      <<",\"physical\":"<<program_stream::quote_json(physical)<<",\"arguments\":"<<program_stream::quote_json(stream.arguments)<<"}\n";
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'lower.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)
        streams=[json.loads(line) for line in ran.stdout.splitlines()]
        self.assertEqual([s['family'] for s in streams],['copy','conv3x3w','copy','copy','copy'])
        engine=IMAGE_ENGINES['copy']
        for stream in streams:
            if stream['family']=='copy':
                descriptor=stream['arguments'].split('--row-copy ',1)[1]
                self.assertEqual(stream['physical'],RowCopy(descriptor).engine_key('copy'))
                self.assertTrue(stream['key'].startswith(engine.submission_prefix+'rowcopy_'))
            else:
                self.assertEqual(stream['physical'],'g1_w66_c1_i64_v4')

    def test_native_strip_phase_rectangles_match_actual_source_rasters(self):
        code=r'''
#include "row_copy.h"
#include <cassert>
#include <iostream>
int main(){
 auto& c=program_stream::catalogue();
CATALOGUE_SETUP
 for(int64_t batch:{1,2})for(int64_t channels:{64,128})for(int64_t width:{130,194})for(bool input:{false,true}){
  dw_stream::Plan p;p.batch=batch;p.real_cin=channels;p.cin=4*channels;p.cout=channels;
  p.h=2;p.w=width/2;p.stride2=true;p.strips=(p.w+61)/62;p.strip_out=(p.w+p.strips-1)/p.strips;
  p.grid_w=p.strip_out+2;p.wp=p.grid_w+2;p.groups=(batch*p.strips*(p.h+2)*p.wp+2047)/2048;
  const int64_t h=input?4:2,w=input?width:width/2,rs=channels<=64?64:128;
  const int64_t wp=w+2,span=wp>66?std::max(2*wp+66,wp+199):198;
  const int64_t rows=batch*(h+2)*wp,block=(4096+span+wp+1)*rs;
  const auto source=window_inputs::output_rows(w+2,rows,rs,block,size_t(block*((channels+127)/128)*2)).value();
  const auto plan=row_copy::dw_gather(p,input,source);
  const auto out=row_copy::dw_output(p,input?p.cin:p.cout);
  std::cout<<batch<<" "<<channels<<" "<<width<<" "<<input<<" "<<source.base<<" "<<source.row_stride<<" "<<source.block_stride<<" "
      <<out.base<<" "<<out.row_stride<<" "<<out.block_stride<<" "<<p.strips<<" "<<p.strip_out<<" "<<p.wp<<" "<<plan.key()<<" "
      <<c.submission_key("parameter_pack",plan.key())<<" "
      <<c.compiler_key({"parameter_pack",c.submission_key("parameter_pack",plan.key()),plan.args()})<<" "<<plan.description()<<"\n";
  for(int defect:{0,1,2,3}){auto bad=source;
   if(defect==0)bad.bytes=size_t(bad.base)*2;if(defect==1)++bad.wp;if(defect==2)bad.strips=2;if(defect==3)bad.base=-1;
   bool rejected=false;try{(void)row_copy::dw_gather(p,input,bad);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  bool rejected=false;try{row_copy::Plan broken{16,16,{}};broken.add(0,0,4,5,4,4);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'map.cpp';binary=cpp.with_suffix('');cpp.write_text(code.replace('CATALOGUE_SETUP',catalogue_setup(catalogue())))
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)
        for line in ran.stdout.splitlines():
            *numbers,key,submission,compiler_key,descriptor=line.split()
            b,c,w,is_input,sbase,srs,sbs,base,rs,bs,strips,so,wp=map(int,numbers)
            spec=RowCopy(descriptor)
            engine=IMAGE_ENGINES['parameter_pack']
            self.assertEqual(submission,engine.submission_prefix+key)
            self.assertEqual(compiler_key,engine.prefix+key)
            self.assertEqual(spec.key,compiler_key)
            self.assertNotEqual(spec.key,key)
            if (b,c,w)==(1,64,130):
                probe,geometry=probe_cases()['x' if is_input else 'dy']
                self.assertEqual(spec.row_copy,probe.row_copy)
                pattern=[(i*137+19)%65536 for i in range(spec.parts[0]//2)]
                golden=expected_words(probe,geometry,pattern,0xa55a)
                touched=[0xa55a]*len(golden)
                for a,d,width,count,step,ds in spec.parts[2]:
                    for i in range(count):
                        aa=(a+i*step)//2;dd=(d+i*ds)//2
                        touched[dd:dd+width//2]=pattern[aa:aa+width//2]
                self.assertEqual(touched,golden)
            self.assertEqual(key,'rowcopy_'+compact_key(descriptor))
            source_bytes,target_bytes,copies=spec.parts
            source=[(i*137+19)%65536 for i in range(source_bytes//2)]
            target=[0]*(target_bytes//2)
            for start,destination,width,count,step,target_step in copies:
                for i in range(count):
                    a=(start+i*step)//2;d=(destination+i*target_step)//2
                    target[d:d+width//2]=source[a:a+width//2]
            sh=4 if is_input else 2;sw=w if is_input else w//2;tc=4*c if is_input else c
            expected=[0]*len(target)
            for batch in range(b):
                for strip in range(strips):
                    for y in range(2):
                        for x in range(so+2):
                            gx=strip*so+x-1
                            if not 0<=gx<w//2 or (not is_input and x in (0,so+1)):continue
                            for channel in range(tc):
                                phase,sc=divmod(channel,c) if is_input else (0,channel)
                                sy=2*y+phase//2 if is_input else y
                                sx=2*gx+phase%2 if is_input else gx
                                src=sbase+(sc//srs)*sbs+((batch*(sh+2)+sy)*(sw+2)+sx)*srs+sc%srs
                                dst=base+(channel//rs)*bs+(((batch*strips+strip)*4+y)*wp+x)*rs+channel%rs
                                expected[dst]=source[src]
            self.assertEqual(target,expected,(b,c,w,is_input))

    def test_parallel_ranges_have_disjoint_byte_envelopes(self):
        from row_copy import parallel_patterns
        spec=RowCopy('8192,8192x128,256,128,25,256,128')
        a,b,axes=next(spec.patterns())
        shards=parallel_patterns(a,b,axes)
        self.assertEqual(len(shards),8)
        expected=[(a+i*256,b+i*128) for i in range(25)]
        got=[(sa+i*256,da+i*128) for sa,da,p in shards for i in range(p[1][0])]
        self.assertEqual(got,expected)
        self.assertEqual(len({d for _,d in got}),25)

    def test_actual_common_stream_adapter_is_dma_only(self):
        tree=ast.parse((ROOT/'xdna_train/_designs/program_streams.py').read_text())
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
                   node.name in ('bind_stream_options','create_program_stream','build_catalogue_stream')]
        class Template:
            def __class_getitem__(cls,arguments):return arguments
        scope=dict(inspect=inspect,Path=Path,np=SimpleNamespace(ndarray=Template,dtype=Template,uint8='byte'),
                   WindowRequest=type('WindowRequest',(),{}),
                   STREAM_ABI={'completion':{'region_bytes':1<<28,'bytes':128}},
                   ProgramStream=lambda key,types,emit:SimpleNamespace(key=key,types=types,emit=emit))
        exec(compile(ast.Module(body=functions,type_ignores=[]),'actual_stream_adapter','exec'),scope)
        spec=RowCopy('8192,8192x128,256,128,25,256,128')
        calls=[]
        def copy(actual,dma,source,target,parsed,*,stage):
            self.assertIs(actual,program)
            self.assertEqual(parsed,spec)
            self.assertEqual((source,target),('source','target'))
            calls.append(stage)
        with patch('row_copy.emit_row_copy',copy):
            stream=scope['create_program_stream'](SimpleNamespace(engine_for=lambda family:SimpleNamespace(name='parameter_pack')),
                                                   'parameter_pack',{'row_copy':spec.row_copy})
        self.assertEqual(stream.key,spec.key)
        self.assertEqual(spec.engine_key('parameter_pack'),spec.key)
        self.assertEqual(spec.key,'parameter_pack_rowcopy_'+compact_key(spec.row_copy))
        with patch('row_copy.emit_row_copy',copy):
            copy_stream=scope['create_program_stream'](SimpleNamespace(engine_for=lambda family:SimpleNamespace(name='copy')),
                                                        'copy',{'row_copy':spec.row_copy})
        self.assertEqual(copy_stream.key,'copy_rowcopy_'+compact_key(spec.row_copy))
        self.assertEqual(stream.types[0][0],(8192,));self.assertEqual(stream.types[2][0],(8192,))
        # Exercise actual builder naming and sidecar publication, not merely
        # equality of a bare C++ suffix and a Python fingerprint.
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);published=[]
            def build(root,request,actual,keep_prj=False):
                published.append(actual.key)
                (output/(actual.key+'.bin')).write_bytes(b'test-only artifact')
                return output,object()
            scope['_build_catalogue_program']=build
            _,physical,_=scope['build_catalogue_stream'](output,
                SimpleNamespace(engine_for=lambda family:SimpleNamespace(name='parameter_pack')),
                'parameter_pack',{'row_copy':spec.row_copy})
            expected=IMAGE_ENGINES['parameter_pack'].prefix+'rowcopy_'+compact_key(spec.row_copy)
            self.assertEqual(physical,expected);self.assertEqual(published,[expected])
            self.assertTrue((output/(expected+'.bin')).is_file())
            payload=json.loads((output/(expected+'.arguments.json')).read_text())
            self.assertEqual(payload,{'family':'parameter_pack','options':{'row_copy':spec.row_copy}})
            self.assertFalse((output/('rowcopy_'+compact_key(spec.row_copy)+'.bin')).exists())
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             [expected+'.arguments.json',expected+'.bin'])
        # No worker-tail locks: neither stream dispatches cores.
        program=SimpleNamespace(complete_stage=lambda *args,**kwargs:self.fail('undispatched worker barrier'))
        stream.emit(program,object(),'source',None,'target',None,object())
        copy_stream.emit(program,object(),'source',None,'target',None,object())
        self.assertEqual(calls,['parameter_pack','copy'])
        with self.assertRaises(ValueError):
            scope['create_program_stream'](SimpleNamespace(engine_for=lambda family:SimpleNamespace(name='parameter_pack')),
                'parameter_pack',{'row_copy':spec.row_copy,'count':32})

    def test_strict_bounds_and_alignment(self):
        for descriptor in ('16,16','16,16x0,0,8,2,4,8','16,16x2,0,4,1,4,4',
                           '16,16x0,0,4,5,4,4','16,16x0,0,4,-1,4,4'):
            with self.subTest(descriptor=descriptor),self.assertRaises(ValueError):RowCopy(descriptor)


if __name__=='__main__':unittest.main()
