"""Packing binds exact bounded P envelopes, including late offsets above256MiB."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from flat_weight_pack import CHUNK, INPUT_WORDS, STATE_WORDS, weight_pack_tiles
from parameter_pack import ParameterPack, canonical_parameter_bytes, canonical_parameter_spans


class ParameterSourceViewTest(unittest.TestCase):
    def test_indexed_windows_preserve_original_tiles(self):
        for cin,cout,kernel in ((3,17,3),(65,17,3),(3,4,7)):
            for transpose in (False,True):
                whole=list(weight_pack_tiles(cin,cout,kernel,transpose))
                for first in (0,len(whole)//2,len(whole)-1):
                    count=min(3,len(whole)-first)
                    self.assertEqual(list(weight_pack_tiles(cin,cout,kernel,transpose,first=first,count=count)),whole[first:first+count])
        for first,count in ((-1,1),(0,0),(10,1),(True,1)):
            with self.assertRaises(ValueError):
                list(weight_pack_tiles(3,17,3,first=first,count=count))

    def test_canonical_entry_reconstructs_flat_p_frame_payloads(self):
        import numpy as np
        from program_catalogue import ParameterPackRequest, ProgramRequest
        from program_streams import create_program_stream
        cases = ((3, 17, 3, {}), (195, 64, 3, {'projection': 'channels', 'part_channels': '128x64x3'}),
                 (3, 64, 7, {'projection': 'stem', 'stride': 2, 'padding': 3}),
                 (512, 100, 1, {}), (3, 32, 4, {'projection': 'four', 'stride2': 7}))
        request = ProgramRequest((ParameterPackRequest(),))
        for cin, cout, kernel, extra in cases:
            opts = dict(cin=cin, cout=cout, kernel=kernel, objects=1, **extra)
            total = ParameterPack(**opts, count=1).tile_count
            values = cin * cout * kernel * kernel
            compact = np.zeros((values + 1) & ~1, dtype=np.uint16)
            compact[:values] = np.arange(values, dtype=np.uint32) % 65521
            padded = np.zeros((values + CHUNK - 1) // CHUNK * CHUNK, dtype=np.uint16)
            padded[:values] = compact[:values]
            interleaved = np.full((len(padded) // CHUNK, STATE_WORDS), 0x7FC1, dtype=np.uint16)
            interleaved[:, 2 * CHUNK:3 * CHUNK] = padded.reshape(-1, CHUNK)
            for first in (0, total - 1):
                options = dict(opts, first=first, count=min(32, total - first))
                spec = ParameterPack(**options)
                stream = create_program_stream(request, 'parameter_pack', dict(options, canonical_input=True))
                self.assertEqual(stream.key, spec.key + '_canonical')
                self.assertEqual(canonical_parameter_bytes(spec), compact.nbytes)
                before = np.zeros((spec.count, INPUT_WORDS), dtype=np.uint16)
                after = before.copy()
                for i, tile in enumerate(spec.tiles):
                    for span in tile.inputs:
                        before[i, span.target:span.target + span.values] = interleaved.ravel()[span.source:span.source+span.values]
                for start, i, target, count in canonical_parameter_spans(spec):
                    after[i, target:target + count] = compact[start:start + count]
                np.testing.assert_array_equal(after, before)

    def test_grouped_canonical_entry_retains_replay_arguments(self):
        from unittest.mock import patch
        import json
        from program_catalogue import ParameterPackRequest, ProgramRequest
        from program_streams import build_catalogue_stream, create_program_stream

        request = ProgramRequest((ParameterPackRequest(),))
        opts = dict(cin=195, cout=64, kernel=3, count=1, objects=1, projection='channels',
                    part_channels='128x64x3', canonical_input=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with patch('program_streams._build_catalogue_program', return_value=(path, None)):
                _, key, _ = build_catalogue_stream(path, request, 'parameter_pack', opts)
            recorded = json.loads((path / (key + '.arguments.json')).read_text())
        self.assertTrue(recorded['options']['canonical_input'])
        self.assertEqual(create_program_stream(request, **recorded).key, key)

    def test_native_and_compiler_bounds_match_actual_reads(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        specs=[]
        for cin,cout in ((3,17),(65,129),(2048,2048)):
            for transpose in (0,1):
                initial=ParameterPack(cin,cout,3,transpose,count=1)
                for first in (0,initial.tile_count-1):
                    specs.append(ParameterPack(cin,cout,3,transpose,first=first,count=1,objects=1))
        for order in (0,1):
            for transpose in (0,1):
                initial=ParameterPack(128,128,3,transpose,count=1,objects=1,
                                      projection='channels',part_channels='128',state_order=order)
                for first in (0,initial.tile_count-1):
                    specs.append(ParameterPack(128,128,3,transpose,first=first,count=1,objects=1,
                                               projection='channels',part_channels='128',state_order=order))
        source=r'''
#include "parameter_pack_layout.h"
#include <cassert>
#include <iostream>
int main(){
  for(int64_t ci=128;ci<=2048;ci+=128)for(int64_t co=128;co<=2048;co+=128){
    const auto rounds=adam_layout::state_chunks(ci,co)/32;
    assert(adam_layout::native_state_supported(ci,co)==((rounds+1)/2<=256 && rounds/2<=256));
    for(const auto& window:adam_layout::flat_windows(adam_layout::state_chunks(ci,co)))
      assert(window.chunks/32<=255);
  }
  assert(!adam_layout::native_state_supported(INT64_MAX-127,128));
  bool rejected=false;try{parameter_pack::source_view(1,1);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  rejected=false;try{parameter_pack::source_view(0,size_t(1)<<28);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  int64_t ci,co,t,first,count,mapped,order;
  while(std::cin>>ci>>co>>t>>first>>count>>mapped>>order){
    auto layout=parameter_pack::layout({ci,co,3},bool(t),10,0,{1,2,2,4},
        mapped?parameter_matrix::Projection{parameter_matrix::ChannelGroups{{ci}}}:parameter_matrix::Projection{parameter_matrix::Original{}},
        parameter_matrix::StateOrder(order));
    const auto view=layout.source_view(first,count);
    std::cout<<view.offset<<' '<<view.bytes<<'\n';
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp,binary=Path(folder)/'source.cpp',Path(folder)/'source'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-g0','-fsanitize=address,undefined','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            rows=''.join(f'{s.cin} {s.cout} {s.transpose} {s.first} {s.count} {int(bool(s.projection))} {s.state_order}\n' for s in specs)
            ran=subprocess.run([str(binary)],input=rows,capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)
        for spec,line in zip(specs,ran.stdout.splitlines(),strict=True):
            view=spec.source_view
            self.assertEqual(tuple(map(int,line.split())),(view.offset,view.bytes),spec)
            self.assertEqual(view.offset%64,0)
            self.assertLess(view.bytes,1<<28)
            for tile in spec.tiles:
                for part in tile.inputs:
                    self.assertGreaterEqual(part.source*2,view.offset)
                    self.assertLessEqual((part.source+part.values)*2,view.offset+view.bytes)
            if spec.cin==2048 and spec.first:
                self.assertGreater(view.offset,1<<28)
                self.assertGreater(spec.state_bytes,1<<28)


if __name__=='__main__':unittest.main()
