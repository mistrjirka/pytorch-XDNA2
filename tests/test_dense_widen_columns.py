"""Host MLIR checks for dense G widening without loading the backend."""
"""Check real emitted DMA, including every wave's completion before local progress."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from unittest.mock import patch
from aie.dialects.aie import AIEDevice, device
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from dma_program import ProgramDma, ResidentDmaWave
from float_loss import float_loss_engine
from program_catalogue import FloatLossRequest, ProgramRequest
from program_streams import create_program_stream
from shared_program import emit_program, place_program

class DenseWidenColumns(unittest.TestCase):
    def test_old_float_transport_does_not_dispatch_stale_secondary_counts(self):
        from shared_program import ProgramImage

        active_masks, worker_drains = [], []
        select = ProgramImage.select_engine
        fence = ProgramDma.sync_shim_token

        def selected(image, name, *, active=lambda c,r: True):
            active_masks.append({(c,r) for c in range(8) for r in range(4) if active(c,r)})
            return select(image,name,active=active)

        def fenced(dma, task):
            if task.lease.channel.direction.name=='S2MM':
                worker_drains.append(task.lease.channel.column)
            return fence(dma,task)

        fragments=('add', 'legacy_widen')
        req=ProgramRequest((FloatLossRequest(fragments),))
        wide=create_program_stream(req,'float_loss',{'bf16_adam_widen':8192})
        old=create_program_stream(req,'float_loss',{'bf16_add':512})
        with mlir_mod_ctx() as ctx, patch.object(ProgramImage,'select_engine',selected), patch.object(ProgramDma,'sync_shim_token',fenced):
            @device(AIEDevice.npu2)
            def dev():
                image=emit_program(place_program((float_loss_engine(fragments),)))
                source, _, target, scratch, marker = wide.argument_types
                @runtime_sequence(source, old.argument_types[1], target, scratch, marker)
                def seq(*args):
                    dma=ProgramDma()
                    wide.emit(image,dma,*args)
                    # RTP is shared with other selected engines. Simulate an
                    # intervening stage overwriting the widen loop count.
                    for col in image.array.cores[1:]:
                        col[0].parameters[8]=7
                    old.emit(image,dma,*args)
                    assert not dma.resources._leases and not dma._rings
            self.assertTrue(ctx.module.operation.verify())
        self.assertEqual(active_masks,[{(c,r) for c in range(8) for r in range(4)},{(0,0)}])
        # Both stages still issue a global marker gather (the final one in
        # each stage uses dma_await_task, separate from numerical shim sync).
        ir=str(ctx.module)
        self.assertEqual(ir.count('aiex.dma_await_task'),16)
        self.assertEqual(worker_drains,list(range(8))+[0])

    def test_real_waves_retire_after_each_column_drain(self):
        for values in (102760448,6422528,65536):
            enqueue=Counter(); retired=Counter(); fences=set(); seen=[[] for _ in range(8)]; progs=Counter()
            q,r,sync,launch=ProgramDma.queue_ring,ProgramDma.ring_progress,ProgramDma.sync_shim_token,ResidentDmaWave.launch
            def queue(self,ring,n):
                assert 0<n<=1024
                enqueue[id(ring)]+=n
                return q(self,ring,n)
            def progress(self,ring,count):
                assert ring.lease.channel.column in fences and count==enqueue[id(ring)] and count>retired[id(ring)]
                retired[id(ring)]=count
                return r(self,ring,count)
            def fence(self,task):
                if task.lease.channel.direction.name=='S2MM':fences.add(task.lease.channel.column)
                return sync(self,task)
            def record(self,specs,terminal,**kwargs):
                fences.clear()
                for k in terminal:
                    tile,_,_,(dst,),_,token=specs[k]
                    _,_,_,(src,),_,_=specs[k-1]
                    col=tile.col.value
                    n,stride=dst.dimensions[0]
                    assert token and stride==10240 and dst.dimensions[1:]==((8,512),(512,1))
                    assert n*2048==src.length and n*4096==dst.length
                    at=src.offset//2048
                    assert src.offset==at*2048 and dst.offset==at*10240
                    seen[col].append((at,n))
                progs['waves']+=1
                before=self.signature
                result=launch(self,specs,terminal,**kwargs)
                progs['templates']+=self.signature!=before
                return result
            with mlir_mod_ctx() as ctx, patch.object(ProgramDma,'queue_ring',queue),patch.object(ProgramDma,'ring_progress',progress),patch.object(ProgramDma,'sync_shim_token',fence),patch.object(ResidentDmaWave,'launch',record):
                @device(AIEDevice.npu2)
                def dev():
                    p=emit_program(place_program((float_loss_engine(('legacy_widen',)),)))
                    req=ProgramRequest((FloatLossRequest(('legacy_widen',)),))
                    stream=create_program_stream(req,'float_loss',{'bf16_adam_widen':values})
                    @runtime_sequence(*stream.argument_types)
                    def seq(*args):
                        dma=ProgramDma();stream.emit(p,dma,*args)
                        assert not dma.resources._leases and not dma._rings
                assert ctx.module.operation.verify()
            cursor=0
            for col in seen:
                for first,n in col:
                    assert cursor==first
                    cursor+=n
            assert cursor==values//1024 and enqueue==retired and len(enqueue)==120
            assert progs == Counter(waves=(13 if values==102760448 else 1),
                                    templates=(2 if values==102760448 else 1))


if __name__ == "__main__":
    unittest.main()
