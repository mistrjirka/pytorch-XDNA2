"""Host tests of the cold optimizer ingress and G write contract."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from unittest.mock import patch
from itertools import product
from aie.dialects.aie import AIEDevice,device
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from dma_program import ProgramDma,ResidentDmaWave
from dense_state_ingress import Ingress,dma_waves
from program_catalogue import ProgramRequest,OptimizerRequest,FloatLossRequest
from program_streams import create_program_stream
from shared_engines import optimizer_engine, float_loss_engine
from shared_program import emit_program,place_program
from dataclasses import replace

class DenseColdIngress(unittest.TestCase):
    def test_real_ingress_field_coverage(self):
        for k,o,c,p,m in [(256,256,0,0,1),(65,129,13,5,1),(33,17,0,0,1),(65,129,13,5,0)]:
            spec=Ingress(k,o,c,p,m)
            expected=defaultdict(set)
            for wave in dma_waves(replace(spec,moments=0),v2=True):
                fields={2,3,4} if m and wave.taps else set(range(5))
                for it in range(wave.count):
                    for tile in range(wave.tiles):
                        chunk=wave.chunk+it*wave.chunk_step+2*tile
                        assert chunk not in expected
                        expected[chunk]=fields
            observed=defaultdict(set)
            g_coverage=set()
            widening=False
            launch=ResidentDmaWave.launch
            def capture(self,specs,terminal,**kw):
                for i in terminal:
                    _,_,_,(frame,),repeat,_=specs[i]
                    dims=frame.dimensions
                    if widening:
                        n,stride=dims[0]
                        assert stride==10240 and dims[1:]==((8,512),(512,1))
                        assert frame.offset%10240==0 and frame.length==n*4096
                        begin=frame.offset//10240
                        fresh=set(range(begin,begin+n)); assert not g_coverage&fresh
                        g_coverage.update(fresh)
                        continue
                    repeats,step=dims[0];tiles,tile_step=dims[1]; fields,words=dims[2]
                    assert repeats==repeat+1 and (tile_step,words)==(5120,512) and dims[3]==(512,1)
                    for it,tile in product(range(repeats),range(tiles)):
                        chunk,offset=divmod(frame.offset+it*step+tile*tile_step,2560)
                        assert offset%512==0
                        field=offset//512
                        fresh=set(range(field,field+fields)); assert not observed[chunk]&fresh
                        observed[chunk]|=fresh
                return launch(self,specs,terminal,**kw)
            args=dict(zip(('dense_ingress_k','dense_ingress_o','dense_ingress_channels','dense_ingress_pixels','dense_ingress_moments'),(k,o,c,p,m)))
            stream=create_program_stream(ProgramRequest((OptimizerRequest(),)),'adam',args)
            wide=create_program_stream(ProgramRequest((FloatLossRequest(('legacy_widen',)),)), 'float_loss',
                                       {'bf16_adam_widen':(spec.state_words//2560)*1024})
            with mlir_mod_ctx() as ctx, patch.object(ResidentDmaWave,'launch',capture):
                @device(AIEDevice.npu2)
                def dev():
                    image=emit_program(place_program((optimizer_engine(),float_loss_engine(('legacy_widen',)))))
                    @runtime_sequence(*stream.argument_types)
                    def seq(*args):
                        dma=ProgramDma();stream.emit(image,dma,*args)
                        assert not dma.resources._leases and not dma._rings
                    if m:
                        # The native cold path appends these two typed streams
                        # in order, bound to the same state BO, before Adam.
                        self.assertEqual(observed, expected)
                        @runtime_sequence(*wide.argument_types)
                        def widen(*args):
                            nonlocal widening
                            widening=True
                            dma=ProgramDma();wide.emit(image,dma,*args)
                            assert not dma.resources._leases and not dma._rings
                self.assertTrue(ctx.module.operation.verify())
            assert set(expected)==set(range(spec.state_words//2560)) and observed==expected
            if m:
                assert g_coverage==set(expected)
                assert all(fields|{0,1}==set(range(5)) for fields in observed.values())
                assert any(fields=={2,3,4} for fields in observed.values())
                if o%128: assert any(fields==set(range(5)) for fields in observed.values())
            else:
                assert all(fields==set(range(5)) for fields in observed.values())


if __name__ == "__main__":
    unittest.main()
