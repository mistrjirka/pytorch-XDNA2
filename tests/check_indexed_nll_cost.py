"""Pinned host-IR cost check for the selected large-table weighted NLL recipe."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))


def check():
    from aie.dialects.aie import AIEDevice,device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from program_catalogue import FloatCENllRequest,ProgramRequest
    from program_streams import create_program_stream
    from shared_engines import float_ce_nll_engine
    from shared_program import emit_program,place_program

    class Probe(ProgramDma):
        def __init__(self):
            super().__init__()
            self.counts=Counter()

        def configure(self,tile,direction,channel,frames,**kw):
            frames=tuple(frames)
            if tile.row.value==0:
                self.counts[direction.name+'_bds']+=len(frames)
                self.counts[direction.name+'_starts']+=1  # every shim task starts once
            return super().configure(tile,direction,channel,frames,**kw)

    rows=2500
    # 20-row initial runs; lookup emits new by-row runs of 170 records.
    def merge_cost(run):
        total=paired=0
        while run<rows:
            total+=(rows+2*run-1)//(2*run)
            paired+=(rows+run-1)//(2*run)
            run*=2
        return total,paired

    a,aa=merge_cost(20)
    b,bb=merge_cost(170)
    captures=(rows+19)//20
    stages=captures+a+b+2
    reads=2*captures+a+aa+b+bb+3
    for classes,flags in ((12289,5),(24577,5),(12289,21),(24577,21)):
        back=bool(flags&16)
        # Backward capture reads only labels; scatter reads records, seed,
        # and total weight via one shim task with three chained descriptors.
        n=stages-1+captures if back else stages
        expected=dict(MM2S_bds=reads+2*captures-1 if back else reads,
                      MM2S_starts=reads-1 if back else reads,
                      S2MM_bds=9*n+(1 if back else 2),S2MM_starts=9*n)
        request=ProgramRequest((FloatCENllRequest(('indexed',)),))
        stream=create_program_stream(request,'float_ce_nll',{'nll_indexed':f'{rows}x{classes}x{flags}x-9223372036854775808'})
        probe=Probe()
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                program=emit_program(place_program((float_ce_nll_engine(('indexed',)),),stack_bytes=64))

                @runtime_sequence(*stream.argument_types)
                def seq(*args):
                    stream.emit(program,probe,*args)
                    assert not list(probe.resources.reserved_channels())
            assert ctx.module.operation.verify()
        print(f'{rows}x{classes} mode={flags}: {dict(probe.counts)} ({n} device fences)',flush=True)
        assert probe.counts==expected,(probe.counts,expected)


if __name__=='__main__':
    check()
