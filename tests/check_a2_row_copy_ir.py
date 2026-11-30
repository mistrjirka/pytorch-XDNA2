"""Check sharded DMA-only row copies against an independent word oracle."""
from pathlib import Path
import sys

import numpy as np
from aie.dialects.aie import AIEDevice, DMAChannelDir, device
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from copy_engine import copy_engine
from dma_program import ProgramDma
from row_copy import RowCopy, emit_row_copy
from shared_program import emit_program, place_program


def addresses(f,repeat):
    from itertools import product
    if f.dimensions is None:
        yield from range(f.offset,f.offset+f.length,4)
        return
    inner=f.dimensions[-3:]
    stride=f.dimensions[0][1] if len(f.dimensions)==4 else 0
    for visit in range(repeat+1):
        for indices in product(*(range(count) for count,_ in inner[:-1])):
            first=f.offset+visit*stride+sum(i*s for i,(_,s) in zip(indices,inner[:-1],strict=True))
            yield from range(first,first+inner[-1][0],4)


def check(rows):
    cols={}
    spec=RowCopy(f'{rows*256},{rows*260}x0,0,128,{rows},256,260')
    layout=place_program((copy_engine(),))

    class Audit(ProgramDma):
        def configure(self,tile,direction,channel,frames,**kwargs):
            if tile.row.value==0:
                assert channel==1
                endpoints=cols.setdefault(tile.col.value,{})
                words=endpoints.setdefault(direction,[])
                for f in frames:
                    words.extend(addresses(f,kwargs.get('repeat_count',0)))
            else:
                assert tile.row.value==1,'DMA-only copy must not feed a core'
            return super().configure(tile,direction,channel,frames,**kwargs)

    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def image():
            p=emit_program(layout)
            @runtime_sequence(np.ndarray[(rows*256,),np.dtype[np.uint8]],np.ndarray[(rows*260,),np.dtype[np.uint8]])
            def seq(source,dst):
                emit_row_copy(p,Audit(),source,dst,spec,stage='copy')
        assert ctx.module.operation.verify()
    assert set(cols)==set(range(8))
    pairs=[]
    for end in cols.values():
        pairs.extend(zip(end[DMAChannelDir.MM2S],end[DMAChannelDir.S2MM],strict=True))
    expected=[(i*256+j,i*260+j) for i in range(rows) for j in range(0,128,4)]
    assert len({b for _,b in pairs})==len(pairs)
    assert sorted(pairs)==expected


if __name__=='__main__':
    for rows in (40,80):
        check(rows)
    print('8-shim row-copy extent and write-once checks passed')
