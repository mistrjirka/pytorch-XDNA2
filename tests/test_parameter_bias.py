"""Bias packing must preserve source envelopes and separate consumer regions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
import parameter_pack
from parameter_pack import ParameterBias, OBJECT_BYTES


class ParameterBiasTest(unittest.TestCase):
    def test_native_control_and_source_views(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        source = r'''
#include "parameter_pack_layout.h"
#include <iostream>
#include <iomanip>
int main(int argc,char** argv) {
  if(argc!=7)return 2;
  parameter_pack::Bias bias{std::stoll(argv[1]),std::stoll(argv[2]),std::stoll(argv[3]),std::stoll(argv[4])};
  const auto first=std::stoll(argv[5]),count=std::stoll(argv[6]);
  const auto view=bias.source_view(first,count);
  std::array<uint8_t,32*64> headers{};
  bias.write_controls(headers.data(),first,count);
  std::cout<<view.offset<<' '<<view.bytes<<' '<<bias.result_bytes<<'\n'<<bias.key(first,count)<<'\n';
  for(auto byte:headers)std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);
  std::cout<<'\n';
}
'''
        cases = [ParameterBias(4, count=1),
                 ParameterBias(129, bias_targets=4, bias_objects=4, bias_slot=2, count=16),
                 ParameterBias(129, bias_targets=4, bias_objects=4, bias_slot=2, first=16, count=1),
                 ParameterBias(65536, first=8176, count=16)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bias.cpp'
            path.write_text(source)
            binary = path.with_suffix('')
            built = subprocess.run([compiler, '-std=c++17', '-O0', '-fsanitize=address,undefined',
                                    '-fno-omit-frame-pointer', '-fno-pie', '-no-pie',
                                    '-I', str(ROOT / 'xdna_train/_native'), str(path), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            for spec in cases:
                done = subprocess.run([str(binary), *map(str, (spec.bias_values, spec.bias_targets,
                                      spec.bias_objects, spec.bias_slot, spec.first, spec.count))],
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                bounds, key, headers = done.stdout.splitlines()
                self.assertEqual(tuple(map(int, bounds.split())),
                                 (spec.source_view.offset, spec.source_view.bytes, spec.pack.result_bytes))
                self.assertEqual('parameter_pack_' + key, spec.key)
                self.assertEqual(bytes.fromhex(headers), spec.pack.headers())

    def test_actual_emitter_uses_only_declared_consumer_regions(self):
        spec = ParameterBias(129, bias_targets=4, bias_objects=4, bias_slot=2, first=16, count=1)
        calls = []
        with patch.object(parameter_pack, 'emit_parameter_pack') as core, \
             patch.object(parameter_pack, 'copy_spans', side_effect=lambda p,d,spans: calls.extend((p,d,*span) for span in spans)):
            parameter_pack.emit_parameter_bias('program', 'dma', 'state', 'headers', 'output', 'scratch', spec)
        core.assert_called_once_with('program', 'dma', 'state', 'headers', 'output', 'scratch', spec.pack)
        region = 1 << 28
        prefixes = bytes((i % 251 for i in range(spec.pack.result_bytes)))
        destinations = [bytearray([0xA5]) * (spec.bias_objects * OBJECT_BYTES + 128)
                        for _ in range(spec.bias_targets)]
        for program, dma, source, target, count, start, end in calls:
            self.assertEqual((program, dma, target), ('program', 'dma', 'output'))
            index, offset = divmod(end, region)
            self.assertTrue(1 <= index <= spec.bias_targets)
            self.assertLessEqual(offset + count, spec.bias_objects * OBJECT_BYTES)
            self.assertEqual((count % 4, start % 4, end % 4), (0, 0, 0))
            data = bytes(count) if source == 'scratch' else prefixes[start:start + count]
            self.assertEqual(len(data), count)
            destinations[index - 1][offset:offset + count] = data
        for destination in destinations:
            self.assertEqual(destination[-128:], bytes([0xA5]) * 128)
            self.assertFalse(any(destination[:spec.bias_slot * OBJECT_BYTES]))
            self.assertFalse(any(destination[(spec.bias_slot + 1) * OBJECT_BYTES:-128]))
            self.assertTrue(any(destination[spec.bias_slot * OBJECT_BYTES:(spec.bias_slot + 1) * OBJECT_BYTES]))
        self.assertTrue(all(destination == destinations[0] for destination in destinations))
        self.assertLess(spec.argument_bytes, 1 << 32)

    def test_direct_half_matches_legacy_record_scatter(self):
        # Run both production loop nests with the same deterministic stand-in
        # for the shared AIE quantizer. This isolates operand and byte layout.
        source=(ROOT/'xdna_train/_designs/pack_flat_kernel.cc').read_text()
        direct=source.split('extern "C" void pack_bias_half',1)[1].split('#endif\n',1)[0]
        legacy=source.split('  const int cin = h[0]',1)[1].removesuffix('#endif\n')
        cpp=r'''
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <algorithm>
using bfloat16=uint16_t;
namespace aie {
template<class T, int N> using vector=std::array<T,N>;
template<int N> auto load_v(const int16_t* p) {
  vector<int16_t,N> v; std::copy_n(p,N,v.begin()); return v;
}
}
void quantize16(const aie::vector<int16_t,16>* rows,int16_t q[9][16]) {
  for(int j=0;j<16;++j) {
    q[0][j]=0;
    for(int k=0;k<8;++k) {
      q[k+1][j]=rows[k][j]&255;
      q[0][j]|=(uint16_t(rows[k][j])>>8);
    }
  }
}
extern "C" void pack_bias_half''' + direct + r'''
void legacy(const bfloat16* in,bfloat16* out) {
  auto* h=reinterpret_cast<const int32_t*>(in);
  const int cin = h[0]''' + legacy + r'''
int main() {
  int n; std::cin>>n;
  uint16_t x[128];for(int i=0;i<128;++i)x[i]=uint16_t((i*1279+17)&65535);
  uint16_t direct[4608]={};
  pack_bias_half(x,direct,0,n); pack_bias_half(x,direct+2304,64,n);
  uint16_t frames[32][72]={};
  for(int i=0;i<(n+7)/8;++i) {
    alignas(4) uint16_t in[512]={};auto* h=reinterpret_cast<int32_t*>(in);
    for(int j=0;j<16;++j)std::cin>>h[j];
    for(int row=0;row<8;++row)for(int j=0;j<16;++j)
      in[32+row*16+j]=x[(8*i/16)*16+j];
    legacy(in,frames[i]);
  }
  uint8_t want[9216]={};
  int src,dst,len;
  while(std::cin>>src>>dst>>len)
    std::copy_n(reinterpret_cast<const uint8_t*>(frames)+src,len,want+dst);
  assert(std::equal(want,want+sizeof(want),reinterpret_cast<uint8_t*>(direct)));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bias.cpp'
            path.write_text(cpp)
            exe=path.with_suffix('')
            subprocess.run(['c++','-std=c++17',str(path),'-o',str(exe)],check=True)
            for count in (1,7,8,9,16,17,63,64,65,127,128):
                spec=ParameterBias(count,count=(count+7)//8)
                data=[count,*[v for tile in spec.pack.tiles for v in tile.header]]
                for copy in spec.copies:data.extend((copy.source,copy.target%(1<<28),copy.bytes))
                subprocess.run([str(exe)],input=' '.join(map(str,data)),text=True,check=True)

    def test_invalid_windows_and_destinations_reject(self):
        for options in ({'bias_values': 0}, {'bias_values': True}, {'bias_values': 65537},
                        {'bias_values': 129, 'bias_targets': 5}, {'bias_values': 129, 'bias_objects': 17},
                        {'bias_values': 129, 'bias_slot': 1}, {'bias_values': 129, 'first': 1},
                        {'bias_values': 129, 'count': 17}, {'bias_values': 4, 'count': 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ParameterBias(**options)


if __name__ == '__main__':
    unittest.main()
