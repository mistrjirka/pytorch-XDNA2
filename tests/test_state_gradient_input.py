"""Raw native/phase dW reaches exactly its original native G fields, never P/M/V."""
from array import array
import ast
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from state_gradient_input import NativeGradientInput, emit_native_gradient_input
from mapped_weight_pack import WeightMap, ChannelGroups


class NativeGradientInputTest(unittest.TestCase):
    def columns(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'xdna_train/_designs/conv3x3w_dw.py').read_text())
        return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
                    and any(isinstance(name,ast.Name) and name.id=='S2_COLS' for name in node.targets))

    def test_original_coordinates_and_native_state_order(self):
        columns=self.columns()
        for cin,cout,s2 in ((128,128,0),(256,128,0),(128,256,0),(128,128,1)):
            for region in (1,2):
                spec=NativeGradientInput(cin,cout,s2,region)
                raw=array('I',(0x3f000000+i for i in range(spec.raw_bytes//4)))
                original=raw.tobytes()
                chunks=((cin//64)*(cout//128)*72+31)//32*32
                got=array('I',[0xdeadbeef])*(chunks*2560)
                expected=got[:]
                written=set()
                for wave in spec.waves(s2_columns=columns):
                    start=(wave.source-region*(1<<28)//2)//2
                    self.assertLessEqual(start+3*6144+(wave.taps-1)*2048+2048,len(raw))
                    self.assertLessEqual(wave.words*2,40960)
                    self.assertEqual(wave.dimensions[0],(wave.taps,wave.tap_stride))
                    self.assertEqual(wave.dimensions[1:],((8,5120),(2,1024),(1024,1)))
                    self.assertEqual(wave.source_dimensions,((wave.taps,4096),(4,12288),(4,1024),(1024,1)))
                    for tap in range(wave.taps):
                        for row in range(4):
                            for half in range(2):
                                src=start+tap*2048+row*6144+half*1024
                                dst=wave.destination//2+tap*wave.tap_stride//2+(2*row+half)*2560
                                self.assertFalse(written.intersection(range(dst,dst+1024)))
                                written.update(range(dst,dst+1024))
                                got[dst:dst+1024]=raw[src:src+1024]
                mapping=WeightMap(cin,cout,3,False,ChannelGroups((cin,)),state_order=1)
                phase_taps={}
                if s2:
                    for col,(phase,dy) in enumerate(columns):
                        for dx in range(3):
                            ky,kx=2*dy-1+phase//2,2*dx-1+phase%2
                            if 0<=ky<3 and 0<=kx<3:
                                self.assertNotIn((ky,kx),phase_taps)
                                phase_taps[ky,kx]=col,dx
                    self.assertEqual(len(phase_taps),9)
                for co in range(cout):
                    for ci in range(cin):
                        for ky in range(3):
                            for kx in range(3):
                                ci_pass=ci//(64 if s2 else 128)
                                col,dx=phase_taps[ky,kx] if s2 else (3*((ci%128)//64)+ky,kx)
                                source=(((ci_pass*(cout//128)+co//128)*6+col)*4+(co%128)//32)*6144
                                source+=dx*2048+((ci%64)//8)*256+((co%32)//8)*64+(ci%8)*8+co%8
                                ordinal=mapping.state_ordinal((co*cin+ci)*9+ky*3+kx)
                                destination=ordinal//1024*2560+ordinal%1024
                                expected[destination]=raw[source]
                self.assertEqual(len(written),cin*cout*9)
                self.assertEqual(got,expected)
                self.assertEqual(raw.tobytes(),original)

    def test_banked_iteration_covers_original_taps_exactly(self):
        from collections import Counter
        for cin,cout,s2 in ((128,256,0),(512,512,0),(256,512,1),(1024,1024,0)):
            with self.subTest(shape=(cin,cout,s2)):
                spec=NativeGradientInput(cin,cout,s2)
                kw={'s2_columns':self.columns()}
                expected=Counter((w.source+t*4096,w.destination+t*w.tap_stride)
                                 for w in spec.waves(**kw) for t in range(w.taps))
                seen=Counter()
                for n,src_step,dst_step,items in spec.batches(**kw):
                    self.assertLessEqual(n,64)
                    self.assertLessEqual(2*len(items),16)
                    self.assertLessEqual(n*len(items),4*256)
                    if n>1:
                        self.assertLessEqual(2*max(src_step,dst_step),1<<22)
                    seen.update((src+i*src_step,dst+i*dst_step) for i in range(n) for src,dst in items)
                self.assertEqual(seen,expected)

    def test_actual_emitter_uses_full_source_and_iterated_native_sink(self):
        from types import SimpleNamespace as NS
        from test_dma_program import DmaProgramTest, tile
        from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
        from dma_program import ProgramDma
        from unittest.mock import Mock, call
        fixture=DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        slot=NS(frame=NS(frame_bytes=40960),offset=0)
        mem=NS(tile=tile(1),arena='arena',locks=tuple(range(12)))
        program=NS(array=NS(memory=[None,mem],shims=[None,tile(0)]),
                   placement=NS(memory=NS(stage=lambda _:NS(frame=lambda _:slot))))
        state=Mock(type=NS(element_type='bf16'))
        dma=ProgramDma()
        dma.resident_sequence_arguments=(state,)
        emit_native_gradient_input(program,dma,state,NativeGradientInput(128,256),s2_columns=self.columns())
        self.assertEqual(fixture.aiex.npu_address_patch.call_count,16)
        self.assertFalse(dma.resources._leases)
        self.assertEqual(fixture.aiex.npu_sync.call_count,3)
        free = lock_value_address(1,1,10)
        self.assertEqual(fixture.aiex.npu_write32.call_args_list[0], call(address=free,value=1))
        self.assertEqual(fixture.aiex.npu_write32.call_args_list[-1], call(address=free,value=2*INPUT_PARTS))
        self.assertEqual(fixture.events[0], 'npu_write32')
        self.assertEqual(fixture.events[-1], 'npu_write32')
        for values in ((0,128),(128,0),(64,128),(128,129),(2048,2048)):
            with self.assertRaises(ValueError): NativeGradientInput(*values)
        with self.assertRaises(ValueError): NativeGradientInput(128,128,s2=True)
        with self.assertRaises(ValueError): list(NativeGradientInput(128,128,1).waves(s2_columns=[]))


if __name__=='__main__': unittest.main()
