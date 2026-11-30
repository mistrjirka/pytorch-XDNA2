"""Word-safe BF16 transforms between compact/raster storage and SampleRows.

One workload stage; the waves below are device instruction epochs, not host
submissions. Each core slot is bounded independently of the sample width.
"""
from dataclasses import dataclass
from math import prod

from dma_program import DmaFrame

from dense_sample_order import GROUP, LANES, WINDOW_OUTPUT_SLOT_BYTES

SLOT = WINDOW_OUTPUT_SLOT_BYTES // 2  # BF16 elements in the shared window slot
MAX_STEP = 1 << 21  # BF16 elements; shim strides are 20-bit words
MAX_ITER = 1 << 6   # shim iteration dimension
FIELDS = tuple('sample_stream_' + name for name in (
    'kind', 'batch', 'channels', 'height', 'width', 'sample_channels', 'wp',
    'row_stride', 'block_stride', 'base', 'extent', 'inverse'))
COPY, ZERO, BRIDGE, FINAL_WORD = range(4)
SELECTOR = -3


def ceil(n, d):
    return (n + d - 1) // d


def words(n):
    return 2 * ceil(n, 2)


def fit_step(step):
    return 0 < step < MAX_STEP and step % 2 == 0


def _with_tail(bulk, end, step):
    yield from range(0, bulk, step)
    if bulk < end:
        yield bulk


@dataclass(frozen=True)
class Rectangle:
    offset: int
    # All dimensions are in BF16 elements. The first dimension is the shim
    # iteration. The verifier checks word alignment even for singleton
    # wrap axes; only the innermost contiguous axis uses a BF16 stride of 1.
    dims: tuple

    @property
    def length(self):
        return prod(n for n, _ in self.dims[-3:])

    def frame(self, buffer):
        return DmaFrame(buffer,self.length,self.offset,dimensions=self.dims)

    def shim(self,buffer):
        n,step=self.dims[0]
        active=tuple((count,stride) for count,stride in self.dims[1:-1] if count!=1)
        if len(active)<=1:
            dims=(((n,step),) if n>1 else ()) + active + (self.dims[-1],)
            return DmaFrame(buffer,self.length*n,self.offset,dimensions=dims),1
        return self.frame(buffer),n

    def __post_init__(self):
        if self.offset % 2 or not 0 < self.length <= SLOT or any(
            not 1 <= n <= ((1023 if self.dims[1][0]==1 or self.dims[2][0]==1 else MAX_ITER)
                          if i==0 else 1023 if i!=3 else 2046)
            or (i != 3 and not (i == 0 and n == 1 and step == 0) and not fit_step(step))
            for i, (n, step) in enumerate(self.dims)
        ) or self.dims[-1][0] % 2 or self.dims[-1][1] != 1:
            raise ValueError('sample stream rectangle exceeds a shim or slot limit')


def rect(at, iterations, it_step, middle, mid_step, inner, in_step, lanes):
    return Rectangle(at, ((iterations, it_step if iterations > 1 else 0),
                          (middle, mid_step if middle > 1 else 2),
                          (inner, in_step if inner > 1 else 2), (lanes, 1)))


def linear(at, n, count, step):
    # Explicit innermost shim wrap has a 10-bit word count. A long linear
    # segment is represented with factoring rather than exceeding that wrap.
    unit = 64 if n % 64 == 0 else 2
    return rect(at, count, step, 1, 1, n // unit, unit, unit)


@dataclass(frozen=True)
class Wave:
    inputs: tuple
    output: Rectangle
    # mode, records per frame, input pitch, output pitch, live lanes, shift
    params: tuple

    @property
    def count(self):
        return self.output.dims[0][0]


@dataclass(frozen=True)
class SampleStream:
    kind: int
    batch: int
    channels: int
    height: int
    width: int
    sample_channels: int
    wp: int
    row_stride: int
    block_stride: int
    base: int
    extent: int
    inverse: int

    def __post_init__(self):
        if self.kind not in (0, 1) or self.inverse not in (0, 1) or min(
                self.batch, self.channels, self.height, self.width, self.sample_channels, self.extent) <= 0:
            raise ValueError('invalid sample stream dimensions')
        if (self.sample_channels % LANES or self.sample_channels < self.columns or
                max(self.extent, self.sample_extent) > ((1 << 63) - 1) // 2):
            raise ValueError('invalid sample stream extent')
        if not self.kind:
            if ((self.height, self.width) != (1, 1) or any((self.wp, self.row_stride, self.block_stride, self.base))
                    or self.extent != words(self.batch * self.channels)):
                raise ValueError('not an entire compact BF16 allocation')
            return
        rs = self.row_stride
        if (self.wp != self.width + 2 or rs not in (64, 128) or (rs == 64 and self.channels > 64) or
                min(self.base, self.block_stride) < 0 or (self.base | self.block_stride | self.extent) & 1):
            raise ValueError('not a canonical word-aligned raster')
        planes = ceil(self.channels, rs)
        if planes > 1 and self.block_stride < self.batch * (self.height + 2) * self.wp * rs:
            raise ValueError('sample raster planes overlap')
        end = (self.base + (planes - 1) * self.block_stride +
               (((self.batch - 1) * (self.height + 2) + self.height - 1) * self.wp + self.width) * rs)
        if end > self.extent:
            raise ValueError('sample raster exceeds its allocation')

    @property
    def columns(self):
        return self.height * self.width * ceil(self.channels, 64) * 64 if self.kind else self.channels

    @property
    def chunks(self):
        return self.sample_channels // LANES

    @property
    def groups(self):
        return ceil(self.batch, GROUP)

    @property
    def sample_extent(self):
        from dense_sample_order import storage_groups
        return storage_groups(self.groups)*GROUP*self.sample_channels

    @property
    def plane(self):
        from dense_sample_order import panel_groups
        return panel_groups(self.groups)*GROUP*LANES

    def at(self,group,row,chunk):
        from dense_sample_order import at
        return at(self.groups,self.chunks,group,row,chunk)

    def zeros(self, group, row, rows, chunk, chunks):
        if not rows or not chunks:
            return
        # Zero frames can be visited in either order. A chunk-outer
        # rectangle has only two active DMA axes (chunk and row), so it
        # uses the 10-bit counted chunk axis instead of 6-bit iteration.
        # This is especially useful for the wide padded sample tail.
        row_outer = tuple(self.zeros_by_row(group, row, rows, chunk, chunks))
        if ceil(rows, SLOT // LANES) * ceil(chunks, 1023) >= len(row_outer):
            yield from row_outer
            return
        for r in range(row, row + rows, SLOT // LANES):
            nr = min(SLOT // LANES, row + rows - r)
            for c in range(chunk, chunk + chunks, 1023):
                nc = min(1023, chunk + chunks - c)
                dst = rect(self.at(group, r, c), nc, self.plane,
                           1, 2, nr, LANES, LANES)
                yield Wave((), dst, (ZERO, 1, 0, dst.length, 0, 0))

    def zeros_by_row(self, group, row, rows, chunk, chunks):
        for c in range(chunk, chunk + chunks, 128):
            nc = min(128, chunk + chunks - c)
            nr = min(rows, SLOT // (LANES * nc))
            if nr == 0:
                continue
            for r in range(row, row + rows, nr * MAX_ITER):
                left = min(row + rows - r, nr * MAX_ITER)
                count, tail = divmod(left, nr)
                for n, pitch, start in ((count, nr, r), (int(bool(tail)), tail, r + count * nr)):
                    if n:
                        dst = rect(self.at(group, start, c), n, pitch * LANES,
                                   nc,self.plane,pitch,LANES,LANES)
                        yield Wave((), dst, (ZERO, 1, 0, dst.length, 0, 0))

    def compact_rows(self, g, r, n, step, odd_row):
        k = self.channels
        # Full multiples of 64 factor into the shim's two counted axes.
        # Odd-origin reads include two extra lanes; keep these short enough
        # for the 1023-word axis even when they have no useful factorization.
        tile = 64 * 31 if odd_row else SLOT
        bulk = k // 64 * 64
        for c in _with_tail(bulk, k, tile):
            live = min(tile, bulk - c) if c < bulk else k - bulk
            a = (g * GROUP + r) * k + c
            s = self.at(g, r, c // 64)
            if self.inverse:
                nout = min(live, k - c - (k % 2))
                if not nout:
                    continue
                nin = ceil(nout + odd_row, 64)
                src = rect(s, n, step * 64, 1, 1, nin,self.plane,64)
                dst = linear(a + odd_row, nout, n, step * k)
                yield Wave((src,), dst, (COPY, 1, src.length, nout, nout, odd_row))
            else:
                nin = words(live + odd_row)
                src = linear(a - odd_row, nin, n, step * k)
                dst = rect(s, n, step * 64, 1, 1, ceil(live,64),self.plane,64)
                yield Wave((src,), dst, (COPY, 1, nin, dst.length, live, odd_row))

    def compact(self, g, rows):
        k = self.channels
        step = 2 if k % 2 else 1
        # The compact rectangles need at most two counted axes; fold
        # rows into the third, up to four 256-pass local queue entries.
        nr = 1023 if fit_step(step*k) else 1
        for parity in range(step):
            count = ceil(max(rows - parity, 0), step)
            # 1023 elements per shim dimension, or resident replay on stride overflow.
            for p in range(0, count, nr):
                yield from self.compact_rows(g, step * p + parity, min(count - p, nr), step, parity)
        if self.inverse and k % 2:
            # Every inter-row word belongs to precisely one wave. The even
            # row's last lane and the odd row's first lane can reside in
            # different chunk planes; stream two aligned sources into the
            # same worker before enabling the final output word.
            pairs = rows // 2
            # 1023 elements per shim dimension, or resident replay on stride overflow.
            for p in range(0, pairs, nr):
                count = min(pairs - p, nr)
                at = (g * GROUP + 2 * p) * k + k - 1
                even = self.at(g, 2 * p, (k - 1) // 64) + (k - 1) % 64
                odd = self.at(g, 2 * p + 1, 0)
                a = rect(even, 1, 0, 1, 1, count, 128, 2)
                b = rect(odd, 1, 0, 1, 1, count, 128, 2)
                dst = rect(at, 1, 0, 1, 1, count, 2 * k, 2)
                yield Wave((a, b), dst, (BRIDGE, count, 2, 2, 1, 0))
            if rows % 2:
                # Last row of the allocation (GROUP is even). Clear the
                # spare half-word; it must not belong to a separate view.
                at = self.batch * k - 1
                s = self.at(g, rows - 1, (k - 1) // 64) + (k - 1) % 64
                yield Wave((linear(s, 2, 1, 0),), linear(at, 2, 1, 0), (FINAL_WORD, 1, 2, 2, 1, 0))

    def raster(self, g, rows):
        rs = self.row_stride
        plane_chunks = rs // 64
        pixel_chunks = ceil(self.channels, 64)
        raster_row = self.wp * rs
        raster_batch = (self.height + 2) * raster_row
        sample_x = pixel_chunks*self.plane
        sample_y = self.width * sample_x
        # Keep width/height ND, splitting only at the descriptor strides or
        # the bounded slot. Channel planes and B groups have independent bases.
        nx = min(self.width, SLOT // 64) if fit_step(sample_x) else 1
        ny = min(self.height, SLOT // (64 * nx)) if fit_step(raster_row) and fit_step(sample_y) else 1
        nr = MAX_ITER if fit_step(raster_batch) else 1
        nc = ceil(self.channels, rs) * plane_chunks if self.inverse else pixel_chunks
        for c in range(nc):
            live = max(0, min(64, self.channels - c * 64))
            for y in range(0, self.height, ny):
                hy = min(ny, self.height - y)
                for x in range(0, self.width, nx):
                    wx = min(nx, self.width - x)
                    span=1023 if nr>1 and (hy==1 or wx==1) else nr
                    for r in range(0,rows,span):
                        n=min(span,rows-r)
                        at = (self.base + self.block_stride * (c // plane_chunks) + (c % plane_chunks) * 64 +
                              (g * GROUP + r) * raster_batch + y * raster_row + x * rs)
                        compact = rect(at, n, raster_batch, hy, raster_row, wx, rs,
                                       64 if self.inverse else words(live))
                        if not live:
                            yield Wave((), compact, (ZERO, 1, 0, compact.length, 0, 0))
                            continue
                        packed = rect(self.at(g, r, (y * self.width + x) * pixel_chunks + c),
                                      n, 64, hy, sample_y, wx, sample_x, 64)
                        src, dst = (packed, compact) if self.inverse else (compact, packed)
                        yield Wave((src,), dst, (COPY, hy * wx, 64 if self.inverse else words(live), 64, live, 0))

    def waves(self):
        used = ceil(self.columns, 64)
        from dense_sample_order import panel_groups
        panel=panel_groups(self.groups)
        for g in range(0,self.groups,panel):
            rows=min(self.batch-g*GROUP,panel*GROUP)
            yield from (self.raster(g,rows) if self.kind else self.compact(g,rows))
            if not self.inverse:
                yield from self.zeros(g,0,rows,used,self.chunks-used)
                yield from self.zeros(g,rows,panel*GROUP-rows,0,self.chunks)


def sample_spec(options):
    if set(options) != set(FIELDS) or any(type(v) is not int for v in options.values()):
        raise ValueError('sample stream requires independent integer geometry fields')
    return SampleStream(*(options[name] for name in FIELDS))


def sample_key(options):
    return 'sample_stream_' + '_'.join(str(options[name]) for name in FIELDS)


def declare_sample_kernel():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    from kernel_declarations import KernelSpec, declare_kernels

    ty = np.ndarray[(SLOT,), np.dtype[bfloat16]]
    return declare_kernels(Path(__file__).with_name('dense_sample_stream_kernel.cc'),
                           {'slot': ty, 'i32': np.int32}, {},
                           (KernelSpec('dense_sample_stream', ('slot', 'slot') + ('i32',) * 6, ('-Oz',)),
                            ))['dense_sample_stream']


def placements(layout):
    from stage_storage import FramePlacement, FrameStorage, StorageType
    result = []
    for port in ('in', 'out'):
        existing = layout.frame(port)
        if existing.frame.frame_bytes < SLOT * 2:
            raise ValueError('sample stream exceeds its existing window port')
        result.append(FramePlacement(FrameStorage(port, (SLOT,), StorageType.BF16), existing.offset))
    return result


def dispatch_sample_mode(selector, sample, ordinary):
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType

    mode = arith.constant(IntegerType.get_signless(32), SELECTOR)
    branch = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, selector, mode), has_else=True)
    with InsertionPoint(branch.then_block):
        sample()
        scf.yield_([])
    with InsertionPoint(branch.else_block):
        ordinary()
        scf.yield_([])


def bind_sample(binding, placement, kernel):
    from aie.dialects import arith, scf
    from aie.iron.controlflow import range_
    from aie.ir import InsertionPoint, IntegerType
    from arena_port import frame_view
    from window_stage import WindowPort

    ie, iff, _, _, oe, of, _ = binding.locks
    a, b = placements(placement.core.stage('window'))
    source = WindowPort(binding.arena, a, iff, ie, binding.cursors, 0)
    target = WindowPort(binding.arena, b, oe, of, binding.cursors, 2)

    def emit():
        i32 = IntegerType.get_signless(32)
        is_mode = lambda mode: arith.cmpi(arith.CmpIPredicate.eq, binding.parameters[2], arith.constant(i32, mode))
        params = tuple(binding.parameters[i] for i in range(2, 8))
        for _ in range_(binding.parameters[1]):
            out = target.acquire(1)
            zero = scf.IfOp(is_mode(ZERO), has_else=True)
            with InsertionPoint(zero.then_block):
                kernel(frame_view(binding.arena, a), out, *params)
                scf.yield_([])
            with InsertionPoint(zero.else_block):
                inp = source.acquire(1)
                first_mode = arith.select(is_mode(BRIDGE), arith.constant(i32, FINAL_WORD), params[0])
                kernel(inp, out, first_mode, *params[1:])
                source.release(1)
                bridge = scf.IfOp(is_mode(BRIDGE))
                with InsertionPoint(bridge.then_block):
                    inp = source.acquire(1)
                    kernel(inp, out, *params)
                    source.release(1)
                    scf.yield_([])
                scf.yield_([])
            target.release(1)
    return emit


def emit_sample_stream(program, dma, spec, source, target, marker, marker_offset, complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame, output_depth, start_dispatch

    array = program.array
    ci, co = (p.offset for p in placements(program.placement.core.stage('window')))
    mi, mo = (p.offset for p in placements(program.placement.memory.stage('window')))
    program.select_engine('window')
    columns = len(array.cores)
    for column in range(columns):
        npu_write32(address=lock_value_address(column, 1, 0), value=1)
    output_depth(array, 1)

    def task(tile, direction, channel, view, count, token=False):
        return dma.configure(tile, direction, channel, [view], repeat_count=count - 1, issue_token=token)

    def local_completion(active):
        # Intra-stage epochs only wake the active row-0 workers. Do not emit
        # a full-array barrier until the final epoch, when every core
        # participates once. Each worker's done lock drains through its own
        # column; all markers land on the same scratch word.
        tasks, drains = [], []
        for column in active:
            core, memory, shim = array.cores[column][0], array.memory[column], array.shims[column]
            ml = memory.locks
            done = program.completed[column, 0]
            wr = task(shim, D.S2MM, 0, frame(marker, 4, marker_offset), 1, token=True)
            tasks += [task(core.tile, D.MM2S, 0, frame(core.arena, 4, co, DmaLocks(done, done, 1, 0)), 1),
                      task(memory.tile, D.S2MM, 0, frame(memory.arena, 4, mo, DmaLocks(ml[2], ml[3])), 1),
                      task(memory.tile, D.MM2S, 1, frame(memory.arena, 4, mo, DmaLocks(ml[3], ml[2])), 1), wr]
            drains.append(wr)
        dma.start(*tasks)
        dma.retire_drained(tasks, drains)

    def ring(tile,direction,channel,view):
        return dma.configure_ring(tile,direction,channel,[view])

    # The sample rectangles partition an independent destination; there
    # are no in-place reads, so waves of one phase are dealt round-robin to
    # the row-0 workers of all columns, each with its own memtile and shim.
    # Hoist worker dispatch and local BDs by transfer shape, including the
    # word-bridge input count. Keep DDR waves separate when their fourth
    # axis already uses hardware iteration.
    phases={}
    for wave in spec.waves():
        shape=(wave.params,tuple(r.length for r in wave.inputs),wave.output.length)
        phases.setdefault(shape,[]).append(wave)
    for i,((work,input_sizes,output_size),waves) in enumerate(phases.items()):
        last=i+1==len(phases)
        # Full and residual templates differ at the L1 slot, 1023-wrap,
        # 64-iteration, 20-bit-stride or 4×256 local queue bounds; group by
        # template so each column replays one shape at a time.
        templates={}
        for wave in waves:
            views=(*[r.shim(source) for r in wave.inputs],wave.output.shim(target))
            key=tuple((view.length,view.dimensions,count) for view,count in views)
            templates.setdefault(key,[]).append((wave,views))
        rounds,tails=[],[]
        for run in templates.values():
            # A full round has the same template on every column. Replay
            # those rounds together and pack the residuals without leaving
            # columns idle just because another geometry has a short tail.
            full=len(run)//columns*columns
            rounds.extend(run[k:k+columns] for k in range(0,full,columns))
            tails.extend(run[full:])
        rounds.extend(tails[k:k+columns] for k in range(0,len(tails),columns))
        counts=[0]*columns
        for entries in rounds:
            for w,(wave,_) in enumerate(entries):
                counts[w]+=wave.count
        active=[w for w in range(columns) if counts[w]]
        if last:
            start_dispatch(array,lambda col,row:(SELECTOR,counts[col],*work) if row==0 else (SELECTOR,))
        else:
            for w in active:
                for index,value in enumerate((SELECTOR,counts[w],*work)):
                    array.cores[w][0].parameters[index]=value
                npu_write32(address=lock_value_address(w,2,6),value=1)

        legs=[]
        for w in range(columns):
            core, memory = array.cores[w][0], array.memory[w]
            ie, iff, _, _, oe, of, _ = core.locks
            ml = memory.locks
            incoming=[]
            if input_sizes and counts[w]:
                ni=input_sizes[0]*2
                incoming=[ring(memory.tile,D.S2MM,4,frame(memory.arena,ni,mi,DmaLocks(ml[0],ml[1]))),
                          ring(memory.tile,D.MM2S,0,frame(memory.arena,ni,mi,DmaLocks(ml[1],ml[0]),packet=(0,PACKET_ROWS[0]))),
                          ring(core.tile,D.S2MM,0,frame(core.arena,ni,ci,DmaLocks(ie,iff)))]
            no=output_size*2
            outgoing=[ring(core.tile,D.MM2S,0,frame(core.arena,no,co,DmaLocks(of,oe))),
                      ring(memory.tile,D.S2MM,0,frame(memory.arena,no,mo,DmaLocks(ml[2],ml[3]))),
                      ring(memory.tile,D.MM2S,1,frame(memory.arena,no,mo,DmaLocks(ml[3],ml[2])))] if counts[w] else []
            legs.append((incoming,outgoing))
        resident=ResidentDmaWave(dma)
        done=[[0,0] for _ in range(columns)]
        for entries in rounds:
            specs,terminal,moved=[],[],[]
            for w,(wave,views) in enumerate(entries):
                shim=array.shims[w]
                incoming,outgoing=legs[w]
                count=wave.count
                reads=count*len(wave.inputs)
                for r in incoming:dma.queue_ring(r,reads)
                for r in outgoing:dma.queue_ring(r,count)
                view,repeats=views[-1]
                terminal.append(len(specs))
                specs.append((shim,D.S2MM,0,(view,),repeats-1,True))
                specs+=[(shim,D.MM2S,0,(v,),n-1,False) for v,n in views[:-1]]
                moved.append((w,reads,count))
            resident.launch(tuple(specs),tuple(terminal))
            for w,reads,count in moved:
                done[w][0]+=reads; done[w][1]+=count
                incoming,outgoing=legs[w]
                for r in incoming:dma.ring_progress(r,done[w][0])
                for r in outgoing:dma.ring_progress(r,done[w][1])
        resident.finish()
        dma.free_synced(tuple(r for incoming,outgoing in legs for r in (*incoming,*outgoing)))
        if last:
            complete()
        else:
            local_completion(active)
