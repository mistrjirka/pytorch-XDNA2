"""Actual native/reference slope headers retain flags and FP32 payload bits."""
from pathlib import Path
import importlib.util
import struct
import subprocess
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


class SlopeHeaderTest(unittest.TestCase):
    def test_native_and_reference_headers(self):
        spec=importlib.util.spec_from_file_location('host',ROOT/'xdna_train/_designs/conv3x3w_host.py')
        host=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host)
        source=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=source.index('std::array<uint8_t, 32> prologue_header(')
        function=source[start:source.index('\nvoid write_prologue_object(',start)]
        code=r'''
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdio>
namespace c10 {struct BFloat16 {uint16_t x;explicit BFloat16(float f){
 uint32_t u;std::memcpy(&u,&f,4);x=(u+0x7fff+((u>>16)&1))>>16;
}};}
enum class XdnaAct {None,Relu,Leaky};
'''+function+r'''
int main(){
 for(uint32_t bits:{0u,0x80000000u,0x3e800000u,0x3e4ccccdu,0xbe4ccccdu,
                   0x00800000u,0x00010000u,0x00000001u,0x3f800000u}){
  float slope;std::memcpy(&slope,&bits,4);
  for(auto act:{XdnaAct::None,XdnaAct::Relu,XdnaAct::Leaky}){
   auto bytes=prologue_header(act,slope,7,3,70,11);
   std::fwrite(bytes.data(),1,bytes.size(),stdout);
  }
 }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp,binary=Path(tmp)/'header.cpp',Path(tmp)/'header'
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++20',str(cpp),'-o',str(binary)],check=True,capture_output=True)
            data=subprocess.check_output([str(binary)])
        offset=0
        for bits in (0,0x80000000,0x3e800000,0x3e4ccccd,0xbe4ccccd,0x00800000,0x00010000,1,0x3f800000):
            scalar=struct.unpack('<f',struct.pack('<I',bits))[0]
            for act in ('none','relu','leaky'):
                slope=scalar if act=='leaky' else 0. if act=='relu' else 1.
                payload=struct.unpack('<I',struct.pack('<f',slope))[0]
                enabled=bool(payload&0xffff)
                bf16=(payload+0x7fff+((payload>>16)&1))>>16
                expected=(7,35,70,(bf16<<16)|(act=='relu')|(4 if enabled else 0),1,11,0,payload if enabled else 0)
                self.assertEqual(struct.unpack('<8I',data[offset:offset+32]),expected)
                reference=host.prologue_object(np.ones(64),np.zeros(64),slope,2,3,5,row0=11)
                words=reference[3072:3104].view(np.uint32).copy()
                words[3]|=int(act=='relu')
                self.assertEqual(tuple(words),expected)
                offset+=32
        self.assertEqual(offset,len(data))


if __name__=='__main__':unittest.main()
