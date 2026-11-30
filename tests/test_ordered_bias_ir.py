"""Pinned IRON extent and ordering checks for compact bias."""
from pathlib import Path
import sys
from unittest.mock import patch

import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))


class OrderedBiasIR(unittest.TestCase):
    def test_ae_and_uneven(self):
        for shape in ((16,3,128,128),(3,5,3,7)):
            with self.subTest(shape=shape):
                check_ordered_bias_partials('x'.join(map(str,(*shape,0,0,0,0,0))),32)

    def test_raster_channels_remain_in_order(self):
        check_ordered_bias_partials('16x32x64x64x66x69696x64x4735552x0',32)
        check_ordered_bias_partials('16x64x32x32x34x18496x64x1325632x0',32)
        check_ordered_bias_partials('3x129x7x9x11x297x128x40960x0',32)
        workers,_,_=check_ordered_bias_partials('3x512x7x9x11x297x128x40960x0',32)
        self.assertEqual(workers,(32,))  # same template for all eight channel groups
        check_ordered_bias_partials('1x64x277x97x99x27621x64x0x0',32)
        check_ordered_bias_partials('15361x129x1x15360x15360x15360x64x983040x2949120',32)


def check_ordered_bias_partials(descriptor,expected_workers):
    from aie.dialects.aie import AIEDevice, DMAChannelDir, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from aie.ir import MemRefType
    import column_bias_ordered as ordered
    import column_bias_raster as raster
    from dma_program import ProgramDma, ResidentDmaWave
    from float_loss import Bf16ColumnSumStream, float_loss_engine
    from program_catalogue import FloatLossRequest, ProgramRequest
    from program_streams import create_program_stream
    from shared_program import ProgramImage, emit_program, place_program

    request=ProgramRequest((FloatLossRequest(('bias',)),))
    spec=Bf16ColumnSumStream(descriptor)
    stream=create_program_stream(request,'float_loss',{'bf16_column_sum':descriptor})
    args_by_value={}; writes=[]; reads=[]; workers=[]; waves=[]; direct=[]
    select=ProgramImage.select_engine
    def record(program,name,*,active):
        workers.append(sum(active(c,r) for c in range(8) for r in range(4)))
        return select(program,name,active=active)

    class CheckedWave(ResidentDmaWave):
        def launch(self,specs,*args,**kwargs):
            reads_source=any(args_by_value[f.data]==0 for _,_,_,frames,_,_ in specs for f in frames)
            waves.append('ingress' if reads_source else 'combine')
            for _,direction,_,frames,_,_ in specs:
                for f in frames:
                    extent=f.length if f.dimensions is None else 1+sum((n-1)*s for n,s in f.dimensions)
                    assert f.offset>=0 and f.offset+extent<=MemRefType(f.data.type).shape[0]
                    if args_by_value[f.data]==3:
                        assert f.dimensions is None
                        (writes if direction==DMAChannelDir.S2MM else reads).append((f.offset,f.offset+f.length))
                    if not spec.compact and args_by_value[f.data]==2 and direction==DMAChannelDir.S2MM:
                        assert f.dimensions is None
                        direct.append((f.offset,f.offset+f.length))
            return super().launch(specs,*args,**kwargs)

    class CheckedRasterDma(ProgramDma):
        def configure(self,tile,direction,channel,frames,**kwargs):
            if tile.row.value==0:
                for f in frames:
                    if args_by_value[f.data]==3 and direction==DMAChannelDir.MM2S:
                        assert not spec.geometry[-1] and f.dimensions is None
                        reads.append((f.offset,f.offset+f.length))
                    if args_by_value[f.data]==2 and direction==DMAChannelDir.S2MM:
                        assert f.dimensions is None
                        assert f.offset+f.length<=spec.destination_bytes
                        if not spec.geometry[-1] and f.offset>=2*(spec.geometry[1]//64*64):
                            direct.append((f.offset,f.offset+f.length))
            return super().configure(tile,direction,channel,frames,**kwargs)

    with patch.object(ordered,'ResidentDmaWave',CheckedWave), patch.object(raster,'ResidentDmaWave',CheckedWave), \
         patch.object(ProgramImage,'select_engine',record), mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def array():
            program=emit_program(place_program((float_loss_engine(('bias',)),)))

            @runtime_sequence(*stream.argument_types)
            def sequence(*args):
                args_by_value.update((value,i) for i,value in enumerate(args))
                stream.emit(program,ProgramDma() if spec.compact else CheckedRasterDma(),*args)

        assert ctx.module.operation.verify()
    if spec.geometry[-1]:
        assert not writes and not reads
    else:
        for ranges in sorted(writes),reads:
            end=0 if spec.compact else 4*(spec.geometry[1]//64*64)
            for begin,stop in ranges:
                assert begin==end
                end=stop
            assert end==spec.partials_bytes
    if not spec.compact:
        end=0
        for begin,stop in sorted(direct):
            assert begin==end
            end=stop
        assert end==spec.destination_bytes
    assert max(workers)==expected_workers
    return tuple(workers),waves.count('ingress'),waves.count('combine')
