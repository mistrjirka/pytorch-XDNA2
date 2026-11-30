"""Physical row gathers retain bits, native order and G-only destinations."""
from dataclasses import fields,replace
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
import row_gradient as rg
import bf16_gradient as gather
from mapped_weight_pack import state_ordinal


class RowGradientsTest(unittest.TestCase):
    def test_native_packets_and_independent_source_scatter(self):
        code=r'''
#include "row_gradient_layout.h"
#include <cassert>
#include <iomanip>
#include <iostream>
int main(int argc,char** argv){
  assert(argc==14);int64_t a[13];for(int i=0;i<13;++i)a[i]=std::stoll(argv[i+1]);
  row_gradient_layout::Source source{{a[0],a[1],a[2],a[3]},
      {1,a[3]+2,a[4],a[5],a[6],a[3]+3,a[7],size_t(a[8])}};
  state_fields::Order order=state_fields::Flat{};
  if(a[9])order=state_fields::Native{a[9],a[10]};
  row_gradient_layout::Window w{source,order,size_t(a[11]),size_t(a[12])};
  if(a[9])for(int64_t i=0;i<source.values;++i)
    assert(parameter_matrix::state_ordinal(a[9],a[10],3,parameter_matrix::logical_index(a[9],a[10],3,i,
        parameter_matrix::StateOrder::Tiled),parameter_matrix::StateOrder::Tiled)==i);
  const auto target=w.target_view();std::cout<<target.offset<<" "<<target.bytes<<"\n";
  for(const auto& phase:w.phases())std::cout<<w.key(phase)<<"\n"<<w.args(phase)<<"\n";
  std::cout<<"HEADERS\n";
  const auto* bytes=reinterpret_cast<const uint8_t*>(w.controls.data());
  for(size_t i=0;i<w.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
  std::cout<<std::dec<<"\n";
  for(const auto& window:w.sources){
    std::cout<<window.view.offset<<" "<<window.view.bytes<<" "<<window.copies.size()<<"\n";
    for(const auto& p:window.copies)std::cout<<p.source<<" "<<p.target<<" "<<p.values<<"\n";
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'rows.cpp',Path(directory)/'rows'
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                            '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            for b,c,h,w,native,first in ((2,3,3,5,False,0),(2,65,3,5,False,0),(2,195,3,5,False,0),
                                       (128,128,3,3,True,0),(128,128,3,3,True,544),(256,128,3,3,True,256)):
                stride=64 if c<=64 else 128
                rows=b*(h+2)*(w+2)+17
                block=(rows+w+3)*stride
                base=(w+3)*stride+16
                capacity=base+((c+127)//128)*block
                count=min(32,(b*c*h*w+255)//256-first)
                numbers=(b,c,h,w,rows,stride,block,base,capacity*2,c if native else 0,b if native else 0,first,count)
                spec=rg.RowGradient(*numbers)
                lines=subprocess.run([str(binary),*map(str,numbers)],check=True,capture_output=True,text=True).stdout.splitlines()
                self.assertEqual(list(map(int,lines.pop(0).split())),[spec.target_view.offset,spec.target_view.bytes])
                phases=[('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]
                for name,index in phases:
                    phase=replace(spec,gradient_row_phase=name,gradient_row_window=index)
                    self.assertEqual('parameter_pack_'+lines.pop(0),phase.key)
                    self.assertEqual(lines.pop(0),' '.join(f'--{field.name.replace("_","-")} {getattr(phase,field.name)}' for field in fields(phase) if field.name!='gradient_read_view'))
                self.assertEqual(lines.pop(0),'HEADERS')
                self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers())
                for window in spec.gathers:
                    self.assertEqual(list(map(int,lines.pop(0).split())),[window.view.offset,window.view.bytes,len(window.copies)])
                    for part in window.copies:self.assertEqual(list(map(int,lines.pop(0).split())),[part.source,part.target,part.values])
                self.assertFalse(lines)
                physical=[0xdead]*capacity
                expected={}
                for batch in range(b):
                    for channel in range(c):
                        for y in range(h):
                            for x in range(w):
                                logical=((batch*c+channel)*h+y)*w+x
                                bits=(logical*4051+37)&0xffff
                                address=base+(channel//128)*block+((batch*(h+2)+y)*(w+2)+x)*stride+channel%128
                                physical[address]=bits
                                expected[state_ordinal(logical,c,b,1) if native else logical]=bits<<16
                result=bytearray([0xa5])*(((spec.values+1023)//1024)*10240)
                for i,tile in enumerate(spec.tiles):
                    frame=[0]*5120
                    for part in tile.inputs:frame[part.target:part.target+part.values]=physical[part.source:part.source+part.values]
                    values=[0 if index==0xffff else frame[288+index] for index in tile.indices]
                    ordinal=(first+i)*256
                    for lane,bits in enumerate(values):
                        self.assertEqual(bits<<16,expected.get(ordinal+lane,0))
                        address=(ordinal+lane)//1024*10240+(ordinal+lane)%1024*4
                        struct.pack_into('<I',result,address,bits<<16)
                self.assertTrue(all(value==0xa5 for offset,value in enumerate(result) if offset%10240>=4096))
                for bad in ({'gradient_row_bytes':base*2},{'gradient_row_stride':63},
                            {'gradient_row_block_stride':1,'gradient_row_channels':195},{'first':1},{'count':33}):
                    with self.assertRaises(ValueError):replace(spec,**bad)

    def test_actual_emitter_barriers_and_nonoverlapping_g_scatter(self):
        spec=rg.RowGradient(2,65,3,5,100,128,14080,768,60000,count=8)
        events=[]
        def run(program,dma,output,scratch,plan):events.append(('run',plan.output_bytes))
        def copy(*args):events.append(('copy',args[4],args[5],args[6]))
        with patch.object(gather,'run_parameter_frames',run),patch.object(gather,'copy_bytes',copy):
            rg.emit_row_gradient(None,None,'source','headers','output','scratch',spec,lambda:events.append(('barrier',)))
        self.assertEqual(events[:2],[('run',512),('barrier',)])
        self.assertEqual(events[66],('run',1024))
        self.assertEqual(events[-1],('barrier',))
        for i in range(32):
            self.assertEqual(events[2+2*i],('copy',64,32*576+i*64,(i+1)*10240))
            self.assertEqual(events[3+2*i],('copy',512,i*512,(i+1)*10240+64))
        self.assertEqual(events[67:-1],[('copy',1024,i*1024,(1<<28)+(i//4)*10240+(i%4)*1024) for i in range(8)])


if __name__=='__main__':unittest.main()
