"""Count actual worker routes and prove disjoint adaptive sweep DDR writes."""
from pathlib import Path
import sys

from aie.dialects.aie import AIEDevice, DMAChannelDir, device
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from adaptive_pool import adaptive_sweep_engine
from dma_program import ProgramDma
from program_catalogue import ProgramRequest
from program_streams import create_program_stream
from shared_program import emit_program, place_program


def check(n,backward):
    source=(1792,1536,9216,1101056)
    target=(2560,2304,20736,1101824)
    pixels=7 if not backward else 4
    if backward:
        source,target=target,source
    geometry=(n,512,4,4,7,7,int(backward),128,*source,*target)
    spec='x'.join(map(str,geometry))
    p=ProgramRequest.from_dict(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',
                                    engines=[{'engine':'adaptive_sweep'}]))
    stream=create_program_stream(p,'adaptive_sweep',{'sweep':spec})
    layout=place_program((adaptive_sweep_engine(),))
    words=[]
    workers=set()

    class Audit(ProgramDma):
        def configure_ring(self,tile,direction,channel,frames):
            if tile.row.value>=2:
                workers.add((tile.col.value,tile.row.value,direction))
            return super().configure_ring(tile,direction,channel,frames)

        def configure(self,tile,direction,channel,frames,**options):
            if tile.row.value==0 and direction==DMAChannelDir.S2MM:
                for f in frames:
                    if f.offset>=1<<28:  # separate worker receipts
                        continue
                    (h,rs),(w,ps),(planes,ss),(pixel,unit)=f.dimensions
                    assert unit==1 and planes==4 and options['repeat_count']==h-1
                    words.extend(f.offset+y*rs+x*ps+i*ss+j for y in range(h) for x in range(w)
                                 for i in range(planes) for j in range(0,pixel,4))
            return super().configure(tile,direction,channel,frames,**options)

    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def design():
            program=emit_program(layout)
            @runtime_sequence(*stream.argument_types)
            def seq(*args):
                stream.emit(program,Audit(),*args)
        assert ctx.module.operation.verify()
    assert workers=={(c,r,d) for c in range(n) for r in range(2,6)
                     for d in (DMAChannelDir.MM2S,DMAChannelDir.S2MM)}
    base,pitch,sample,plane=target
    expected={base+b*sample+p*plane+y*pitch+x*256+word for b in range(n) for p in range(4)
              for y in range(pixels) for x in range(pixels) for word in range(0,256,4)}
    assert len(words)==len(set(words)) and set(words)==expected


if __name__=='__main__':
    for batch in (1,8):
        for inverse in (False,True):
            check(batch,inverse)
    print('adaptive row routes and DDR write-once checks passed')
