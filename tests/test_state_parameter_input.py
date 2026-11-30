"""A native context handoff copies only P and requires the current allocation version."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from state_parameter_input import ParameterInput, emit_parameter_input


class StateParameterInputTest(unittest.TestCase):
    def test_actual_dma_only_parameter_fields_and_positive_locks(self):
        from array import array
        from types import SimpleNamespace, ModuleType
        from unittest.mock import patch
        dialect=ModuleType('aie.dialects.aie')
        dialect.DMAChannelDir=SimpleNamespace(MM2S='read',S2MM='write')
        transfers=ModuleType('split_transfers')
        transfers.frame=lambda buffer,length,offset,**kw:dict(buffer=buffer,length=length,offset=offset,**kw)
        locks=ModuleType('dma_program')
        locks.DmaLocks=lambda acquire,release:(acquire,release)
        for chunks,capacity in ((1,2048),(33,32768),(160,40960)):
            spec=ParameterInput(chunks)
            source=array('H',(i%65536 for i in range(chunks*5120)))
            original=source.tobytes()
            destination=array('H',[0x3333])*(chunks*5120)
            expected=destination[:]
            for chunk in range(chunks): expected[chunk*5120+2048:chunk*5120+3072]=source[chunk*5120+2048:chunk*5120+3072]
            memory=SimpleNamespace(tile='memory',arena='arena',locks=list(range(12)))
            temporary=SimpleNamespace(offset=4096,frame=SimpleNamespace(frame_bytes=capacity))
            program=SimpleNamespace(array=SimpleNamespace(memory=[None,memory],shims=[None,'shim']),
                placement=SimpleNamespace(memory=SimpleNamespace(stage=lambda _:SimpleNamespace(frame=lambda _:temporary))))
            events=[]
            class Dma:
                def configure(self,tile,direction,channel,frames,**kw):
                    events.append('configure')
                    return tile,direction,channel,frames[0],kw
                def start(self,fill,read,sink,src):
                    events.append('start')
                    self_tasks=(src,fill,read,sink)
                    self_test.assertEqual([(t[0],t[1],t[2]) for t in self_tasks],
                        [('shim','read',1),('memory','write',5),('memory','read',3),('shim','write',1)])
                    self_test.assertEqual(fill[3]['locks'],(10,11))
                    self_test.assertEqual(read[3]['locks'],(11,10))
                    self_test.assertEqual(fill[3]['length'],src[3]['length']*2)
                    self_test.assertEqual(read[3]['length'],fill[3]['length'])
                    self_test.assertLessEqual(fill[3]['length'],capacity)
                    a,b=src[3],sink[3]
                    self_test.assertEqual(a['buffer'],'state')
                    self_test.assertEqual(b['buffer'],'state')
                    self_test.assertEqual(a['dims'],b['dims'])
                    (count,stride),(lanes,unit)=a['dims']
                    self_test.assertEqual((stride,lanes,unit),(5120,1024,1))
                    self_test.assertEqual(a['length'],count*lanes)
                    self_test.assertEqual(a['offset']-b['offset'],(1<<28)//2)
                    start=a['offset']-(1<<28)//2
                    for row in range(count):
                        destination[b['offset']+row*stride:b['offset']+row*stride+lanes]=source[start+row*stride:start+row*stride+lanes]
                def retire_drained(self,tasks,tokens):
                    events.append('retire')
                    self_test.assertEqual(tokens,[tasks[-1]])
            self_test=self
            with patch.dict(sys.modules,{'aie.dialects.aie':dialect,'split_transfers':transfers,'dma_program':locks}):
                emit_parameter_input(program,Dma(),'state',spec)
            self.assertEqual(destination,expected)
            self.assertEqual(source.tobytes(),original)
            self.assertEqual(events,['configure']*4+['start','retire'] if chunks==1 else
                             (['configure']*4+['start','retire'])*len(list(spec.waves(capacity))))
        for chunks in (0,-1,True,(1<<28)//10240+1):
            with self.assertRaises(ValueError): ParameterInput(chunks)
        with self.assertRaises(ValueError): list(ParameterInput(1).waves(1024))

    def test_actual_native_source_requires_shape_generation_epoch_and_extent(self):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None: self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=native.index('std::shared_ptr<Conv3x3wPacked> native_parameter_source(')
        method=native[start:native.index('// The flat arena:',start)]
        source=r'''
#include "allocation_version.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
struct Conv3x3wPacked {uint64_t bytes=160*5120*2;};
struct Allocation {std::shared_ptr<const allocation_version::Identity> id=std::make_shared<const allocation_version::Identity>();uint64_t epoch=7;};
namespace at {struct Tensor {Allocation* allocation;};}
Allocation* allocation_from_tensor(const at::Tensor& p){return p.allocation;}
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp,const Allocation& a){return allocation_version::matches(stamp,a.id,a.epoch);}
struct Param {int64_t cin=128,cout=128;std::shared_ptr<Conv3x3wPacked> s=std::make_shared<Conv3x3wPacked>();std::array<std::optional<allocation_version::Stamp>,3> pmv;};
Param* active=nullptr;
Param* find_param(const at::Tensor&){return active;}
''' + method + r'''
int main(){
  Allocation allocation;at::Tensor p{&allocation};Param target,current;active=&current;
  current.pmv[0].emplace(allocation.id,7);
  assert(native_parameter_source(target,p)==current.s);
  target.pmv[0].emplace(allocation.id,7);assert(!native_parameter_source(target,p));target.pmv[0].reset();
  for(int invalid=0;invalid<8;++invalid){
    auto saved=current.s;auto stamp=current.pmv[0];auto identity=allocation.id;
    if(invalid==0)active=nullptr;
    if(invalid==1)active=&target;
    if(invalid==2)current.s=target.s;
    if(invalid==3)current.cin=256;
    if(invalid==4)current.s=std::make_shared<Conv3x3wPacked>(Conv3x3wPacked{8});
    if(invalid==5)allocation.id=std::make_shared<const allocation_version::Identity>();
    if(invalid==6)allocation.epoch=8;
    if(invalid==7)current.pmv[0].reset();
    assert(!native_parameter_source(target,p));
    current.s=saved;current.pmv[0]=stamp;current.cin=128;allocation.id=identity;allocation.epoch=7;active=&current;
  }
  current.s->bytes=target.s->bytes=(uint64_t(1)<<28)+64;assert(!native_parameter_source(target,p));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'source.cpp',Path(directory)/'source'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined',
                                  '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__': unittest.main()
