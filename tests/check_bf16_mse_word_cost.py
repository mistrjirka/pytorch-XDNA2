"""Capped pinned host-IR checks for whole-plane odd BF16 MSE gradient words."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))


def check():
    from aie.dialects.aie import AIEDevice,device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from program_catalogue import FloatReduceRequest,ProgramRequest
    from program_streams import create_program_stream
    from shared_engines import float_reduce_engine
    from shared_program import emit_program,place_program

    class Probe(ProgramDma):
        def __init__(self):
            super().__init__()
            self.counts=Counter()

        def configure(self,tile,direction,channel,frames,**kw):
            frames=tuple(frames)
            if tile.row.value==0:
                self.counts[direction.name+'_bds']+=len(frames)
            return super().configure(tile,direction,channel,frames,**kw)

        def start(self,*tasks):
            for task in tasks:
                if task.lease.channel.row==0:
                    self.counts[task.lease.channel.direction.name+'_starts']+=1
            return super().start(*tasks)

    # Fixed pinned IR receipts for these shapes. Count physical descriptor
    # definitions and initial starts, not patches/pushes of a resident bank.
    # The pre-packet model assumed column 0 and counted one descriptor per
    # logical plane. Row packets instead reserve 3/4/8 sink/X/RHS BDs per
    # live column, plus seed and completion BDs. A replay is not a new BD.
    cases = []
    for b, c, h, w in ((2,3,1,1), (2,3,3,3), (1,129,3,3), (1,516,3,3)):
        pitch = 128 if c > 64 else 64
        columns = 8 if c > 64 else 1
        recipe = f'odd,{b},{c},{h},{w},{pitch},{w+2},{b*(h+2)*(w+2)*pitch},0'
        cases.append((recipe, (13*columns, 3*columns, 8+3*columns, 8+columns)))
    for c in (256, 1024, 4096):
        pitch = (2+2)*(4+2)*128
        # Forward uses the scalar partial stream. Backward allocates
        # resident map banks and publishes the gradient on the live columns.
        forward, backward = ((11,4,9,9), (14,6,14,10)) if c == 256 else ((20,6,9,9), (56,24,32,16))
        cases.append((f'blocked,1,{c},2,4,{pitch},0,0', forward))
        cases.append((f'blocked,1,{c},2,4,{pitch},{pitch},0', backward))
    for n in (8*4096, 32*4096):
        # Eight columns with one ingress and one egress; eight done drains.
        cases.append((f'{n},16,0', (8,8,16,16)))
    for recipe,expected in cases:
        if recipe.startswith('blocked,'):
            fragments=('blocked_map',) if int(recipe.split(',')[-2]) else ('blocked',)
        else:
            fragments=('relu',) if recipe.endswith(',16,0') else ('edge',)
        request=ProgramRequest((FloatReduceRequest(fragments),))
        stream=create_program_stream(request,'float_reduce',{'loss_reduce':recipe})
        probe=Probe()
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                program=emit_program(place_program((float_reduce_engine(fragments),),stack_bytes=64))
                @runtime_sequence(*stream.argument_types)
                def seq(*args):
                    stream.emit(program,probe,*args)
                    assert not list(probe.resources.reserved_channels())
            assert ctx.module.operation.verify()
        print(recipe,dict(probe.counts),flush=True)
        names = ('MM2S_bds', 'MM2S_starts', 'S2MM_bds', 'S2MM_starts')
        assert probe.counts == dict(zip(names, expected, strict=True)), (recipe, probe.counts, expected)


if __name__=='__main__':
    check()
