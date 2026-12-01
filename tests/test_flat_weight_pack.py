"""Flat parameter envelopes preserve every BF16 value and BFP16 group identity."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from flat_weight_pack import CHUNK,HEADER_WORDS,INPUT_WORDS,STATE_WORDS,weight_pack_tiles
from parameter_pack import ParameterPack
from flat_weight_pack import consumer_chunks, weight_objects
from test_adam_layout import compiler_geometry
import shutil
import subprocess
import tempfile


class FlatWeightPackTest(unittest.TestCase):
    def test_aligned_envelopes_and_quantizer_record_coverage(self):
        for cin,cout,kernel in [(3,17,1),(3,17,3),(65,17,3),(3,4,4),(3,4,7),(8,8,17)]:
            for transpose in (False,True):
                with self.subTest(cin=cin,cout=cout,kernel=kernel,transpose=transpose):
                    taps=kernel*kernel
                    values=cin*cout*taps
                    chunks=(values+CHUNK-1)//CHUNK
                    state=[-1]*(chunks*STATE_WORDS)
                    for w in range(values):
                        chunk,lane=divmod(w,CHUNK)
                        state[chunk*STATE_WORDS+2*CHUNK+lane]=w
                    seen=set()
                    for tile in weight_pack_tiles(cin,cout,kernel,transpose):
                        frame=[-2]*INPUT_WORDS
                        _,_,_,_,co,ci,co_tile,ci_tile,tap,ntaps,row_words,split,nstep,kstep,_,_=tile.header
                        for part in tile.inputs:
                            self.assertEqual((part.source%16,part.target%16,part.values%16),(0,0,0))
                            self.assertGreaterEqual(part.target,HEADER_WORDS)
                            self.assertLessEqual(part.source+part.values,len(state))
                            self.assertLessEqual(part.target+part.values,INPUT_WORDS)
                            self.assertEqual(part.source//STATE_WORDS,(part.source+part.values-1)//STATE_WORDS)
                            self.assertGreaterEqual(part.source%STATE_WORDS,2*CHUNK)
                            self.assertLessEqual(part.source%STATE_WORDS+part.values,3*CHUNK)
                            frame[part.target:part.target+part.values]=state[part.source:part.source+part.values]
                        for c,i,t in itertools.product(range(min(co_tile,cout-co)),range(min(ci_tile,cin-ci)),range(ntaps)):
                            logical=((co+c)*cin+ci+(i if split else 0))*taps+tap
                            row=c*ci_tile+i if split else c
                            column=logical%16+(0 if split else i*taps)+t
                            self.assertEqual(frame[HEADER_WORDS+row*row_words+column],((co+c)*cin+ci+i)*taps+tap+t)
                        for band in tile.records:
                            self.assertEqual(band.source%4,0)
                            self.assertEqual(band.length,nstep*9)
                            if band.k_group >= ((cout if transpose else cin)+7)//8:
                                continue
                            for n in range(band.n,min(band.n+nstep,cin if transpose else cout)):
                                key=(n,band.k_group,band.tap)
                                self.assertNotIn(key,seen)
                                seen.add(key)
                    ns,ks=(cin,cout) if transpose else (cout,cin)
                    self.assertEqual(seen,set(itertools.product(range(ns),range((ks+7)//8),range(taps))))

    def test_native_headers_and_consumer_slots_match_compiler(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        geometry=compiler_geometry(root)
        counts=','.join(str(len(phase)) for phase in geometry['S2_TAPS'])
        source='''
#include "parameter_pack_layout.h"
#include <iostream>
int main(){
  int64_t cin,cout,kernel,transpose,slot,mode;
  while(std::cin>>cin>>cout>>kernel>>transpose>>slot>>mode){
    auto p=parameter_pack::layout({cin,cout,kernel},bool(transpose),slot,mode,{COUNTS});
    std::cout<<p.objects<<' '<<p.blocks<<' '<<p.tiles<<' '<<p.packed_offset<<' '<<p.result_bytes<<' '<<p.headers_bytes<<'\\n';
    for(auto i:{int64_t(0),p.tiles-1}){for(auto v:p.header(i))std::cout<<v<<' ';std::cout<<'\\n';}
  }
}
'''.replace('COUNTS',counts)
        cases=[(ci,co,k,t,s,m) for ci,co in [(3,64),(32,32),(65,129)] for k in (1,2,3,4) for t in (0,1)
               for s in (9,10) for m in ((0,3) if k==3 else (0,))]
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'packing.cpp'
            binary=Path(directory)/'packing'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],input=''.join(' '.join(map(str,case))+'\n' for case in cases),capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)
        lines=iter(ran.stdout.splitlines())
        for ci,co,k,t,s,m in cases:
            tiles=list(weight_pack_tiles(ci,co,k,bool(t)))
            spec=ParameterPack(ci,co,k,t,count=min(32,len(tiles)),objects=1,slot=s,stride2=m)
            phases=None
            if m:
                chunks=consumer_chunks(co if t else ci)
                phases=geometry['s2_dx_slots'](chunks,m-1) if t else geometry['s2_fwd_slots'](chunks,m)
            objects=weight_objects(ci,co,k,bool(t),s,m,phases)
            expected=[objects.objects_per_block,objects.blocks,len(tiles),spec.packed_offset,
                      spec.packed_offset+objects.bytes,((len(tiles)+31)//32)*32*64]
            self.assertEqual(list(map(int,next(lines).split())),expected,(ci,co,k,t,s,m))
            self.assertEqual(tuple(map(int,next(lines).split())),tiles[0].header)
            self.assertEqual(tuple(map(int,next(lines).split())),tiles[-1].header)
        self.assertEqual(list(lines),[])

    def test_plain_spatial_objects_keep_tap_order_and_dy_flip(self):
        for k in (2,4):
            taps=k*k
            for transpose in (False,True):
                slot=9 if transpose else 10  # plain readers do not load a dX prologue
                objects=weight_objects(65,65,k,transpose,slot)
                prologue=int(not transpose)
                self.assertEqual(len(objects.slots),2*taps)
                for chunk,tap in itertools.product(range(2),range(taps)):
                    expected=chunk*(taps+prologue)+prologue+(taps-1-tap if transpose else tap)
                    self.assertEqual(objects.slots[chunk,tap],expected)
                with self.assertRaisesRegex(ValueError,'unsupported parameter object recipe'):
                    ParameterPack(32,32,k,int(transpose),count=1,slot=slot,stride2=1,objects=1)

    def test_stream_windows_and_header_padding(self):
        request=ParameterPack(3,17,3,count=3)
        self.assertEqual(len(request.headers()),32*64)
        self.assertEqual(request.tile_count,3)
        with self.assertRaises(ValueError):
            ParameterPack(3,17,3,count=4)
        for args in [(0,1,3),(1,0,3),(1,1,0),(True,1,3),(2049,1,3),(1,1,65)]:
            with self.assertRaises(ValueError):
                next(weight_pack_tiles(*args))


if __name__=='__main__':
    unittest.main()
