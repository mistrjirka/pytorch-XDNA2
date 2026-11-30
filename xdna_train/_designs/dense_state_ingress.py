"""Batched shim word gathers and bit-exact BF16 Adam state projection."""
from dataclasses import dataclass, replace
from pathlib import Path

from dma_program import DmaFrame, DmaLocks
from dense_state_order import chunk as panel_chunk, panel_channels

FIELDS = tuple('dense_ingress_' + x for x in ('k', 'o', 'channels', 'pixels', 'moments'))
STRIDE = (1 << 20) - 1
REPEATS = 64
SHIM_INPUT_BDS = 15  # the shared 16-BD shim bank also holds the output BD
PAIRED_COLUMNS = 16
IN_BYTES = 3 * 32 * 32 * 4
OUT_BYTES = 5 * 1024 * 2
# Adam's pack mode uses nonnegative values, including 2 + bias lanes.
MODE = -3


def ceil(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Band:
    at: int
    count: int
    physical_step: int
    valid: int
    logical: int
    logical_step: int


@dataclass(frozen=True)
class Wave:
    chunk: int
    count: int
    chunk_step: int
    rows: int
    columns: int
    flags: int
    # Enclosing-word source taps, first in words, inner axes in words.
    taps: tuple
    source_step: int
    tiles: int = 1


@dataclass(frozen=True)
class Ingress:
    k: int
    o: int
    channels: int
    pixels: int
    moments: int

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()) or min(self.k, self.o) <= 0 or min(self.channels, self.pixels) < 0:
            raise ValueError('dense ingress requires positive shape and optional integer projection')
        if (self.moments not in (0, 1) or bool(self.pixels) != bool(self.channels) or
                self.channels and self.channels * self.pixels != self.k):
            raise ValueError('invalid dense ingress projection or moments')
        step = self.pixels or 1
        if max(self.k if self.k % 2 else self.k // 2, step if step % 2 else step // 2) > STRIDE:
            raise ValueError('dense ingress source stride exceeds shim word field')
        if self.state_words * 4 >= (1 << 63):
            raise ValueError('dense ingress state extent overflow')

    @property
    def key(self):
        return f'adam_dense_ingress_k{self.k}_o{self.o}_c{self.channels}_p{self.pixels}_m{self.moments}'

    @property
    def kp(self):
        return 128 * ceil(self.pixels * 64 * ceil(self.channels, 64) if self.pixels else self.k, 128)

    @property
    def op(self):
        return 128 * ceil(self.o, 128)

    @property
    def chunks(self):
        return self.kp * self.op // 1024

    @property
    def source_words(self):
        return ceil(self.k * self.o, 2)

    @property
    def state_words(self):
        return 32 * ceil(self.chunks, 32) * (OUT_BYTES // 4)

    @staticmethod
    def bands(valid, padded, stride):
        for i in range(0, stride, 32):
            full = max(0, (valid - i + stride - 32) // stride)
            total = ceil(padded - i, stride)
            if full:
                yield Band(i, full, stride, 32, i, stride)
            tail = min(32, max(0, valid - (i + full * stride)))
            if tail:
                yield Band(i + full * stride, 1, stride, tail, i + full * stride, stride)
            if full + bool(tail) < total:
                yield Band(i + (full + bool(tail)) * stride, total - full - bool(tail), stride, 0, 0, 0)

    def columns(self):
        if not self.pixels:
            yield from self.bands(self.k, self.kp, 64)
            return
        pitch = 64 * ceil(self.channels, 64)
        if 2 * pitch // 64 * 8 * (OUT_BYTES // 4) <= STRIDE:
            for c in range(0, pitch, 32):
                live = max(0, min(32, self.channels - c))
                # Same source word parity across two pixels, and same ci%64.
                for p in range(min(2, self.pixels)):
                    yield Band(p * pitch + c, ceil(self.pixels - p, 2), 2 * pitch, live,
                               c * self.pixels + p, 2 if live else 0)
        else:
            # The output iteration stride can overflow across large pixel
            # planes. Stripe within each pixel instead of emitting each tile.
            for p in range(self.pixels):
                for b in self.bands(self.channels, pitch, 64):
                    yield Band(p * pitch + b.at, b.count, 64, b.valid,
                               b.logical * self.pixels + p, b.logical_step * self.pixels)
        for b in self.bands(0, self.kp - pitch * self.pixels, 64) if self.kp != pitch * self.pixels else ():
            yield Band(pitch * self.pixels + b.at, b.count, b.physical_step, 0, 0, 0)

    def chunk(self, r, c):
        return ((r // 128 * (self.kp // 64) + c // 64) * 4 + r % 128 // 32) * 2 + c % 64 // 32

    def waves(self):
        step = self.pixels or 1
        for rb in self.bands(self.o, self.op, 128):
            for cb in self.columns():
                have = rb.valid and cb.valid
                dsr = rb.logical_step * self.k // 2 if have else 0
                dsc = cb.logical_step // 2 if have else 0
                dtr = rb.physical_step * self.kp // 1024
                dtc = cb.physical_step // 64 * 8
                wr = min(REPEATS, rb.count) if max(dsr, dtr * OUT_BYTES // 4) <= STRIDE else 1
                wc = min(REPEATS, cb.count) if max(dsc, dtc * OUT_BYTES // 4) <= STRIDE else 1
                # Repeat on the larger fitting axis; the other indexes strips.
                along_r = wr >= wc
                first, second, limit = (cb, rb, wr) if along_r else (rb, cb, wc)
                for a in range(first.count):
                    for b in range(0, second.count, limit):
                        i, j = (b, a) if along_r else (a, b)
                        n = min(limit, second.count - b)
                        chunk = self.chunk(rb.at + i * rb.physical_step, cb.at + j * cb.physical_step)
                        ds, dt = (dsr, dtr) if along_r else (dsc, dtc)
                        if not have:
                            yield Wave(chunk, n, dt, 0, 0, 0, (), 0)
                            continue
                        source = (rb.logical + i * rb.logical_step) * self.k + cb.logical + j * cb.logical_step
                        nr, nc = 1 + self.k % 2, 1 + step % 2
                        flags = nr - 1 + 2 * (nc - 1) + 4 * (source % 2) + 8 * self.moments
                        taps = []
                        for rp in range(min(nr, rb.valid)):
                            for cp in range(min(nc, cb.valid)):
                                rows, cols = ceil(rb.valid - rp, nr), ceil(cb.valid - cp, nc)
                                sr, sc = nr * self.k // 2, nc * step // 2
                                at = (source + rp * self.k + cp * step) // 2
                                if at + (rows - 1) * sr + (cols - 1) * sc + (n - 1) * ds >= self.source_words:
                                    raise ValueError('dense ingress word envelope exceeds compact source')
                                taps.append((at, (rows, sr), (cols, sc)))
                        yield Wave(chunk, n, dt, rb.valid, cb.valid, flags, tuple(taps), ds)
        padding = self.state_words // (OUT_BYTES // 4) - self.chunks
        if padding:
            yield Wave(self.chunks, padding, 1, 0, 0, 0, (), 0)


def panel_waves(spec):
    """Group whole output row tiles in the first counted shim dimension."""
    pitch=64*ceil(spec.channels,64) if spec.pixels else 0
    panel=panel_channels(pitch)
    step=spec.pixels or 1
    for at in range(0,spec.op,panel):
        width=min(panel,spec.op-at)
        live=max(0,min(width,spec.o-at))
        row_runs=[]
        if live//32:
            if spec.k%2:
                row_runs.extend((i*32,32,1) for i in range(live//32))
            else:
                # The source's row axis counts individual rows (10-bit wrap).
                tiles_per_bd=1023//32
                for tile in range(0,live//32,tiles_per_bd):
                    row_runs.append((tile*32,32,min(tiles_per_bd,live//32-tile)))
        if live%32: row_runs.append((live//32*32,live%32,1))
        end=ceil(live,32)*32
        if end<width: row_runs.append((end,0,(width-end)//32))
        for r,rows,tiles in row_runs:
            for cb in spec.columns():
                ds=cb.logical_step//2 if rows and cb.valid else 0
                dt=cb.physical_step//64*(width//16)
                # One resident width-one ring: four queue entries, 256
                # frame passes per entry, for both input and output.
                limit=min(REPEATS,1024//tiles) if max(ds,dt*(OUT_BYTES//4))<=STRIDE else 1
                for first in range(0,cb.count,limit):
                    n=min(limit,cb.count-first)
                    physical=cb.at+first*cb.physical_step
                    chunk=panel_chunk(at+r,physical,spec.kp,spec.op,panel)
                    if not rows or not cb.valid:
                        yield Wave(chunk,n,dt,0,0,0,(),0,tiles)
                        continue
                    source=(at+r)*spec.k+cb.logical+first*cb.logical_step
                    nr,nc=1+spec.k%2,1+step%2
                    flags=nr-1+2*(nc-1)+4*(source%2)
                    taps=[]
                    for rp in range(min(nr,rows)):
                        for cp in range(min(nc,cb.valid)):
                            a=(source+rp*spec.k+cp*step)//2
                            taps.append((a,(ceil(rows*tiles-rp,nr),nr*spec.k//2),(ceil(cb.valid-cp,nc),nc*step//2)))
                    yield Wave(chunk,n,dt,rows,cb.valid,flags,tuple(taps),ds,tiles)
    padding=spec.state_words//(OUT_BYTES//4)-spec.chunks
    if padding:yield Wave(spec.chunks,padding,1,0,0,0,(),0)


def dma_waves(spec, *, v2=False):
    """Use fourth-axis iteration only on a standalone shim BD.

    With even K and a full pair of odd-strided columns, pair their
    enclosing words in one 3-axis frame. Other multi-tap inputs expand
    iteration into an explicit BD chain, splitting only at the BD bank.
    """
    for w in (panel_waves(spec) if v2 else spec.waves()):
        # Flat even-row ingress starts each 32-channel band on a word.
        # Both BF16 lanes are in that same word; no parity BD chain needed.
        if not spec.moments and not spec.pixels and w.flags==2 and len(w.taps)==2 and w.columns%2==0:
            if w.taps[0]==w.taps[1]:
                yield replace(w,flags=64,taps=(w.taps[0],))
                continue
        if not spec.moments and not (w.flags & 1) and w.flags & 2 and w.columns % 2 == 0 and len(w.taps) == 2:
            (at, rows, cols), (odd, _, _) = w.taps
            gap = odd - at
            if gap > 0:
                yield replace(w, flags=w.flags | PAIRED_COLUMNS,
                              taps=((at, rows, cols, (2, gap)),))
                continue
        if w.tiles>1 and len(w.taps)>1:
            # Multi-BD parity legs transfer a whole tile at a time, not
            # all rows of one parity followed by all rows of the other.
            for i in range(w.tiles):
                taps=tuple((a+i*w.rows*rstep,(nr//w.tiles,rstep),inner) for a,(nr,rstep),inner in w.taps)
                yield from split_wave(replace(w,chunk=w.chunk+2*i,taps=taps,tiles=1),spec.moments)
            continue
        yield from split_wave(w,spec.moments)


def split_wave(w,moments):
    taps_per_chunk = len(w.taps) * (3 if moments else 1)
    limit = SHIM_INPUT_BDS // taps_per_chunk if taps_per_chunk > 1 else REPEATS
    for offset in range(0, w.count, limit):
        taps = tuple((at + offset * w.source_step, *axes) for at, *axes in w.taps)
        yield replace(w, chunk=w.chunk + offset * w.chunk_step, count=min(limit, w.count-offset), taps=taps)


def shim_input_frames(w, sources):
    from math import prod

    if len(sources) * len(w.taps) == 1:
        at, *axes = w.taps[0]
        shape = ((w.count, w.source_step if w.count > 1 else 0), *((1, 1),) * (3-len(axes)), *axes)
        return (DmaFrame(sources[0], prod(n for n, _ in axes), at, dimensions=shape),), w.count-1
    frames = tuple(DmaFrame(source, prod(n for n, _ in axes), at + i*w.source_step, dimensions=tuple(axes))
                   for i in range(w.count) for source in sources for at, *axes in w.taps)
    if len(frames) > SHIM_INPUT_BDS:
        raise ValueError('dense ingress chain exceeds shim descriptor bank')
    return frames, 0


def ingress_spec(options):
    if set(options) != set(FIELDS):
        raise ValueError('dense ingress requires its complete logical geometry and mode')
    return Ingress(*(options[f] for f in FIELDS))


def placements():
    from stage_storage import FramePlacement, FrameStorage, StorageType
    return (FramePlacement(FrameStorage('ingress_in', (IN_BYTES // 2,), StorageType.BF16), 0),
            FramePlacement(FrameStorage('ingress_out', (OUT_BYTES // 2,), StorageType.BF16), IN_BYTES))


def declare_kernel():
    import numpy as np
    from ml_dtypes import bfloat16
    from kernel_declarations import KernelSpec, declare_kernels
    types = {'in': np.ndarray[(IN_BYTES // 2,), np.dtype[bfloat16]],
             'out': np.ndarray[(OUT_BYTES // 2,), np.dtype[bfloat16]], 'i32': np.int32}
    return declare_kernels(Path(__file__).with_name('dense_state_ingress_kernel.cc'), types, {},
                           (KernelSpec('dense_state_ingress', ('in', 'out', 'i32', 'i32', 'i32'), ('-Oz',)),))['dense_state_ingress']


def bind_worker(binding, kernel, ordinary):
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType
    from aie.iron.controlflow import range_
    from arena_port import ArenaPort, frame_view

    ip, op = placements()
    ie, iff, _, _, oe, of, _ = binding.locks
    src = ArenaPort(binding.arena, ip, iff, ie, binding.cursors, 0)
    dst = ArenaPort(binding.arena, op, oe, of, binding.cursors, 2)
    def emit():
        mode, count, rows, cols, flags = (binding.parameters[i] for i in range(5))
        def eq(left, value):
            return arith.cmpi(arith.CmpIPredicate.eq, left, arith.constant(IntegerType.get_signless(32), value))
        branch = scf.IfOp(eq(mode, MODE), has_else=True)
        with InsertionPoint(branch.then_block):
            src.reset(); dst.reset()
            for _ in range_(count):
                out = dst.acquire(1)
                zero = scf.IfOp(eq(rows, 0), has_else=True)
                with InsertionPoint(zero.then_block):
                    kernel(frame_view(binding.arena, ip), out, rows, cols, flags)
                    scf.yield_([])
                with InsertionPoint(zero.else_block):
                    inp = src.acquire(1)
                    kernel(inp, out, rows, cols, flags)
                    src.release(1)
                    scf.yield_([])
                dst.release(1)
            scf.yield_([])
        with InsertionPoint(branch.else_block):
            ordinary()
            scf.yield_([])
    return emit


def ingress_worker_stripes(w):
    # For a multi-tile shim rectangle the row axis is contiguous between
    # 32-row worker frames. Split only its residual tiles, never duplicate P.
    if w.tiles>=4 and w.tiles%4:
        head=w.tiles//4*4
        for first,tiles in ((0,head),(head,w.tiles-head)):
            taps=tuple((at+first*w.rows*stride,(tiles*w.rows,stride),*inner)
                       for at,(_,stride),*inner in w.taps)
            yield replace(w,chunk=w.chunk+2*first,taps=taps,tiles=tiles)
        return
    from math import gcd
    quantum=4//gcd(4,w.tiles)
    head=w.count//quantum*quantum
    for first,count in ((0,head),(head,w.count-head)):
        if count:
            taps=tuple((at+first*w.source_step,*axes) for at,*axes in w.taps)
            yield replace(w,chunk=w.chunk+first*w.chunk_step,count=count,taps=taps)


def emit_ingress(program, dma, p, m, state, v, spec, complete, *, legacy=False, panel_order=False):
    if legacy:
        # Pinned fixture oracle. Native catalogue requests use panel_order.
        return _emit_ingress_legacy(program,dma,p,m,state,v,spec,lambda: complete(()))
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from split_transfers import output_depth, start_dispatch

    array=program.array
    ip,op=placements()
    words=OUT_BYTES//4
    # Reuse each shim's fourth axis for a single BO. P initializes every
    # field; M/V overwrite only their own words, including exact zero pads.
    source_spec=replace(spec,moments=0)
    phases={}
    for raw in dma_waves(source_spec,v2=panel_order):
        for w in ingress_worker_stripes(raw):
            size=sum(f.length for f in shim_input_frames(w,(p,))[0])*4
            size//=w.tiles*(w.count if len(w.taps)>1 else 1)
            workers=max(r for r in (1,2,4) if w.count*w.tiles%r==0)
            phases.setdefault((w.rows,w.columns,w.flags,size,workers),[]).append(w)
    fields=((p,0),(m,3),(v,4)) if spec.moments else ((p,0),)
    for source,field in fields:
        for (rows,cols,flags,size,workers),waves in phases.items():
            if field and not size:
                continue  # P initializes the entire wholly padded chunk
            # Cold Adam owns all P/M/V inputs and overwrites every G
            # prefix before publishing or consuming state. ParameterOnly
            # and wholly padded chunks still use the full-object drain.
            output_field=field or (2 if spec.moments and size else 0)
            output_bytes=2048 if output_field else OUT_BYTES
            columns=[waves[col::len(array.shims)] for col in range(len(array.shims))]
            program.select_engine('state',active=lambda col,row: bool(columns[col]) and row<workers)
            output_depth(array,1)
            for col,runs in enumerate(columns):
                if runs:
                    npu_write32(address=lock_value_address(col,1,0),value=workers)
                    for row in range(workers):npu_write32(address=lock_value_address(col,row+2,0),value=1)
            def params(col,row):
                if row>=workers or not columns[col]:return (0,)*6
                return MODE,sum(w.count*w.tiles for w in columns[col])//workers,rows,cols,flags|(32 if output_field else 0),0
            start_dispatch(array,params)
            rings=[[] for _ in columns]
            for col,runs in enumerate(columns):
                if not runs:continue
                mem=array.memory[col]
                ml=mem.locks
                assert workers*(size+output_bytes)<=program.placement.memory.stage('state').arena_bytes
                sends,drains=[],[]
                def bd(binding,n,offset,lock,packet=None):
                    return DmaFrame(binding.arena,n,offset,packet,DmaLocks(*lock))
                def ring(binding,direction,ch,frames):
                    rings[col].append(dma.configure_ring(binding.tile,direction,ch,frames))
                if size:ring(mem,D.S2MM,4,[bd(mem,workers*size,0,(ml[0],ml[1],workers,workers))])
                for row,core in enumerate(array.cores[col][:workers]):
                    ie,iff,_,_,oe,of,_=core.locks
                    if size:
                        sends.append(bd(mem,size,row*size,(ml[1],ml[0]),(0,PACKET_ROWS[row])))
                        ring(core,D.S2MM,0,[bd(core,size,ip.offset,(ie,iff))])
                    at=workers*size+row*output_bytes
                    a,b=ml[2+2*row:4+2*row]
                    ring(core,D.MM2S,0,[bd(core,output_bytes,op.offset,(of,oe))])
                    ring(mem,D.S2MM,row,[bd(mem,output_bytes,at,(a,b))])
                    drains.append(bd(mem,output_bytes,at,(b,a)))
                if sends:ring(mem,D.MM2S,0,sends)
                ring(mem,D.MM2S,1,drains)
            from dma_program import ResidentDmaWave
            resident=ResidentDmaWave(dma)
            counts=[0]*len(columns)
            def signature(w):
                incoming, repeat=shim_input_frames(w,(source,)) if size else ((),0)
                return (w.tiles,w.count,w.chunk_step,repeat,tuple((f.length,f.dimensions) for f in incoming))
            epochs={}
            # At most eight physical shims per launch. Each rectangle comes
            # from the 64-iteration, queue and 16-BD bounds in dma_waves.
            for index in range(max(map(len,columns))):
                key=tuple(signature(runs[index]) if index<len(runs) else () for runs in columns)
                epochs.setdefault(key,[]).append(index)
            for index in (i for run in epochs.values() for i in run):  # replay by exact geometry
                tasks,drains=[],[]
                for col,runs in enumerate(columns):
                    if index>=len(runs):continue
                    w=runs[index]
                    shim=array.shims[col]
                    visits=w.count*w.tiles//workers
                    for ring in rings[col]:dma.queue_ring(ring,visits)
                    if size:
                        incoming,repeat=shim_input_frames(w,(source,))
                        tasks.append((shim,D.MM2S,0,incoming,repeat,False))
                    inner=((w.tiles,2*words),(1,512),(512,1)) if output_field else ((w.tiles,2*words),(5,512),(512,1))
                    dims=((w.count,w.chunk_step*words if w.count>1 else 0),*inner)
                    drains.append((shim,D.S2MM,0,(DmaFrame(state,w.tiles*output_bytes//4,w.chunk*words+output_field*512,
                                                          dimensions=dims),),w.count-1,True))
                    counts[col]+=visits
                resident.launch((*drains,*tasks),range(len(drains)))
                for col in range(len(columns)):
                    for ring in rings[col]:dma.ring_progress(ring,counts[col])
            resident.finish()
            complete(tuple(task for column in rings for task in column))
            for col,runs in enumerate(columns):
                if runs:
                    npu_write32(address=lock_value_address(col,1,0),value=2*INPUT_PARTS)
                    for row in range(workers):npu_write32(address=lock_value_address(col,row+2,0),value=2)


def _emit_ingress_legacy(program, dma, p, m, state, v, spec, complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from split_transfers import frame, output_depth, start_dispatch

    from itertools import islice

    array = program.array
    ip, op = placements()
    words = OUT_BYTES // 4
    waves = iter(dma_waves(spec))
    while batch := tuple(islice(waves, len(array.shims))):
        # Reprogram every selector after the preceding full barrier. The
        # final batch can leave additional columns unfed.
        program.select_engine('state', active=lambda col, row: col < len(batch) and row == 0)
        output_depth(array, 1)
        for col in range(len(batch)):
            npu_write32(address=lock_value_address(col, 1, 0), value=1)
            npu_write32(address=lock_value_address(col, 2, 0), value=1)

        def params(col, row):
            if col < len(batch) and row == 0:
                w = batch[col]
                return MODE, w.count, w.rows, w.columns, w.flags, 0
            return (0,) * 6

        start_dispatch(array, params)
        tasks, drains = [], []
        for col, w in enumerate(batch):
            core, mem, shim = array.cores[col][0], array.memory[col], array.shims[col]
            ie, iff, _, _, oe, of, _ = core.locks
            ml = mem.locks
            def task(tile, direction, channel, *frames, token=False):
                return dma.configure(tile, direction, channel, frames, repeat_count=w.count - 1, issue_token=token)

            def shim_dims(step, inner):
                return ((w.count, step if w.count > 1 else 0), (1, 1), *inner)

            if w.taps:
                incoming, repeat = shim_input_frames(w, (p, m, v) if spec.moments else (p,))
                size = sum(f.length for f in incoming) * (repeat + 1) * 4 // w.count
                tasks.extend((task(mem.tile, D.S2MM, 4, frame(mem.arena, size, ip.offset, DmaLocks(ml[0], ml[1]))),
                              task(mem.tile, D.MM2S, 0, frame(mem.arena, size, ip.offset, DmaLocks(ml[1], ml[0]),
                                                              packet=(0, PACKET_ROWS[0]))),
                              task(core.tile, D.S2MM, 0, frame(core.arena, size, ip.offset, DmaLocks(ie, iff))),
                              dma.configure(shim, D.MM2S, 0, incoming, repeat_count=repeat)))
            sink = task(shim, D.S2MM, 0, DmaFrame(state, words, w.chunk * words,
                        dimensions=shim_dims(w.chunk_step * words, ((5, 512), (512, 1)))), token=True)
            tasks.extend((task(core.tile, D.MM2S, 0, frame(core.arena, OUT_BYTES, op.offset, DmaLocks(of, oe))),
                          task(mem.tile, D.S2MM, 0, frame(mem.arena, OUT_BYTES, op.offset, DmaLocks(ml[2], ml[3]))),
                          task(mem.tile, D.MM2S, 1, frame(mem.arena, OUT_BYTES, op.offset, DmaLocks(ml[3], ml[2]))), sink))
            drains.append(sink)
        dma.start(*tasks)
        dma.retire_drained(tasks, drains)
        complete()
