"""A field's physical order is independent of its optimizer consumer's G order."""
from dataclasses import fields,replace
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from field_gradient import FieldGradient
from mapped_weight_pack import state_ordinal


class FieldGradientOrderTest(unittest.TestCase):
    def test_native_controls_payloads_and_independent_orders(self):
        code=r'''
#include "field_gradient_layout.h"
#include <iomanip>
#include <iostream>
int main(int argc,char** argv){
  if(argc!=8)return 1;
  const int64_t values=std::stoll(argv[1]),role=std::stoll(argv[2]);
  const bool from=std::stoi(argv[3]),to=std::stoi(argv[4]);
  const size_t first=std::stoull(argv[5]),count=std::stoull(argv[6]);
  state_fields::Order source=state_fields::Flat{},target=state_fields::Flat{};
  if(from)source=state_fields::Native{128,128};if(to)target=state_fields::Native{128,128};
  try{
    field_gradient_layout::Window w{{values,state_fields::Field(role),source},target,first,count};
    for(const auto& phase:w.phases())std::cout<<w.key(phase)<<"\n"<<w.args(phase)<<"\n";
    std::cout<<"HEADERS\n";const auto* bytes=reinterpret_cast<const uint8_t*>(w.controls.data());
    for(size_t i=0;i<w.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
    std::cout<<std::dec<<"\n";
    for(const auto& window:w.sources){std::cout<<window.view.offset<<" "<<window.view.bytes<<" "<<window.copies.size()<<"\n";
      for(const auto& p:window.copies)std::cout<<p.source<<" "<<p.target<<" "<<p.values<<"\n";}
  }catch(const std::exception&){return std::stoi(argv[7])?0:2;}
  return std::stoi(argv[7])?3:0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'fields.cpp',Path(directory)/'fields'
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                            '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            for source_native,target_native in ((0,1),(1,0),(1,1),(0,0)):
                values=128*128*9
                for role in range(3):
                    source=[0xdead]*(((values+1023)//1024)*5120)
                    expected=[0]*values
                    for logical in range(values):
                        original=state_ordinal(logical,128,128,source_native)
                        destination=state_ordinal(logical,128,128,target_native)
                        bits=(logical*4051+37)&0xffff
                        source[original//1024*5120+(2+role)*1024+original%1024]=bits
                        expected[destination]=bits<<16
                    for first in (0,544):
                        spec=FieldGradient(values,role,128 if source_native else 0,128 if source_native else 0,
                                           128 if target_native else 0,128 if target_native else 0,first,32)
                        lines=subprocess.run([str(binary),str(values),str(role),str(source_native),str(target_native),str(first),'32','0'],check=True,capture_output=True,text=True).stdout.splitlines()
                        for phase,index in [('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]:
                            current=replace(spec,gradient_field_phase=phase,gradient_field_window=index)
                            self.assertEqual('parameter_pack_'+lines.pop(0),current.key)
                            self.assertEqual(lines.pop(0),' '.join(f'--{field.name.replace("_","-")} {getattr(current,field.name)}' for field in fields(current) if field.name not in ('gradient_read_view','gradient_field_destination','gradient_field_overlay')))
                        self.assertEqual(lines.pop(0),'HEADERS');self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers())
                        for window in spec.gathers:
                            self.assertEqual(list(map(int,lines.pop(0).split())),[window.view.offset,window.view.bytes,len(window.copies)])
                            for part in window.copies:self.assertEqual(list(map(int,lines.pop(0).split())),[part.source,part.target,part.values])
                        self.assertFalse(lines)
                        result=bytearray([0xa5])*spec.target_view.bytes
                        for i,tile in enumerate(spec.tiles):
                            frame=[0]*5120
                            for part in tile.inputs:frame[part.target:part.target+part.values]=source[part.source:part.source+part.values]
                            for lane,index in enumerate(tile.indices):
                                actual=0 if index==0xffff else frame[288+index]<<16
                                self.assertEqual(actual,expected[(first+i)*256+lane])
                                struct.pack_into('<I',result,(i//4)*10240+(i%4)*1024+lane*4,actual)
                        self.assertTrue(all(value==0xa5 for offset,value in enumerate(result) if offset%10240>=4096))
            for values,role,native,first,count in ((0,0,0,0,1),(147456,3,1,0,1),(1025,0,1,0,1),(147456,0,0,1,1)):
                subprocess.run([str(binary),str(values),str(role),str(native),'0',str(first),str(count),'1'],check=True,capture_output=True,text=True)
            for changes in ({'gradient_field_role':3},{'gradient_field_source_cout':0},{'first':1},{'count':33}):
                with self.assertRaises(ValueError):replace(FieldGradient(147456,0,128,128,count=32),**changes)


if __name__=='__main__':unittest.main()
