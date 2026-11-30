"""Compile test-only 32-worker images for exact dW affine arithmetic."""
import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO),str(REPO/'xdna_train/_designs')]
from aie.dialects.aie import DMAChannelDir as D
from aie.iron.controlflow import range_
from arena_port import ArenaPort
from halfword_copy_rows import row_rings
from kernel_declarations import KernelSpec, declare_kernels
from program_catalogue import STREAM_ABI
from shared_program import ImageEngine, PreparedEngine, build_program_stream
from split_transfers import frame, output_depth, start_dispatch
from stage_storage import FrameStorage, StageStorage, StorageType

NAME = 'pointwise_fixture'
LANES, ROWS, COLS = 256, 4, 8
INPUT, OUTPUT = 16 * 192, LANES * 2
REGION = STREAM_ABI['completion']['region_bytes']


def byte_shape(n):
    return np.ndarray[(n,), np.dtype[np.int8]]


def engine(leaky):
    def bank(rows):
        return (FrameStorage('in',(rows*INPUT,),StorageType.BYTE),
                FrameStorage('out',(rows*OUTPUT,),StorageType.BYTE))

    def prepare():
        flags = ('-Oz','-DDW_POINTWISE_LEAKY') if leaky else ('-Oz',)
        fn, = declare_kernels(Path(__file__).with_name('dw_pointwise_hw_fixture.cc'), {
            'i':byte_shape(INPUT),'o':byte_shape(OUTPUT),'n':np.int32}, {},
            (KernelSpec('dw_pointwise_fixture',('i','o','n'),flags),)).values()
        fn.resolve()
        def bind(binding, placement, _c, _r, _done):
            layout = placement.core.stage(NAME)
            ie, ir, _, _, oe, ready, _ = binding.locks
            src = ArenaPort(binding.arena,layout.frame('in'),ir,ie,binding.cursors,0)
            out = ArenaPort(binding.arena,layout.frame('out'),oe,ready,binding.cursors,2)
            def run():
                src.reset(); out.reset()
                for _ in range_(binding.parameters[0]):
                    fn(src.acquire(1),out.acquire(1),binding.parameters[1])
                    src.release(1); out.release(1)
            return run
        return PreparedEngine((fn,),bind)

    return ImageEngine(NAME,'leaky' if leaky else 'relu',StageStorage(NAME,bank(1),3072),
                       StageStorage(NAME,bank(ROWS),0),64,2,1,prepare)


def emit(visits, program, dma, x, _unused, out, _other, marker):
    array = program.array
    program.select_engine(NAME)
    output_depth(array,1)
    slope = int(np.float32(0.2).view(np.int32))
    tasks, drains, rings = [], [], []
    for col, shim in enumerate(array.shims):
        rings.extend(row_rings(program,dma,col,ROWS,(INPUT,),OUTPUT,stage=NAME))
        tasks.append(dma.configure(shim,D.MM2S,0,(frame(x,visits*ROWS*INPUT,col*visits*ROWS*INPUT),)))
        drains.append(dma.configure(shim,D.S2MM,0,(frame(out,visits*ROWS*OUTPUT,col*visits*ROWS*OUTPUT),),issue_token=True))
    start_dispatch(array,lambda _c,_r:(visits,slope))
    for r in rings:
        dma.queue_ring(r,visits)
    dma.start(*tasks,*drains)
    dma.retire_drained([*tasks,*drains],drains)
    dma.free_synced(rings)
    program.complete_stage(NAME,dma,marker,REGION,element_bytes=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    args = ap.parse_args()
    for leaky in (False,True):
        mode = 'leaky' if leaky else 'relu'
        root = args.output/mode
        e = engine(leaky)
        for n in (1,8):
            types = (byte_shape(COLS*ROWS*n*INPUT),byte_shape(4),byte_shape(COLS*ROWS*n*OUTPUT),
                     byte_shape(4),byte_shape(REGION+STREAM_ABI['completion']['bytes']))
            build_program_stream(root,(e,),types,partial(emit,n),f'pointwise_{n}')
            print(mode,n,flush=True)


if __name__ == '__main__':
    main()
