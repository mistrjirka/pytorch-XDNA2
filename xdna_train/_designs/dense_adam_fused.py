"""Word-address plan for dense BF16-gradient Adam with two packed outputs."""
from dataclasses import dataclass
from itertools import islice
from math import prod

from dense_state_order import chunk
from dma_resources import DMA_QUEUE_MAX_PASSES
from dense_weight_pack import (
    CHUNK, COLS, HALF_WORDS, MAX_ITER, MAX_STRIDE, OBJECT_WORDS,
    STATE_WORDS, DensePack,
)

REGION_WORDS = (256 << 20) // 4
G_WORDS = CHUNK // 2
PMV_OFFSET = CHUNK
# One column processes two co128 pairs per repeat. Each row consumes one
# co64 quad. Using co for rows makes the four chunks in each row adjacent
# in state; using ci for rows would add another counted shim axis to PMV.
PAIR_CHUNKS = 8
QUAD_CHUNKS = 4
FIELD_BYTES = CHUNK * 2
PMV_BYTES = 3 * FIELD_BYTES
INPUT_BYTES = PMV_BYTES + FIELD_BYTES
PACK_BYTES = HALF_WORDS * 4
QUAD_IN_BYTES = QUAD_CHUNKS * INPUT_BYTES
QUAD_OUT_BYTES = QUAD_CHUNKS * PMV_BYTES + 2 * PACK_BYTES
ENGINE = 'dense_adam'


@dataclass(frozen=True)
class Transfer:
    offset: int
    dimensions: tuple[tuple[int, int], ...]

    @classmethod
    def counted(cls, offset, dims, count, step):
        # ND D0/D1 wraps have ten bits. Factor both 1536-word PMV and
        # 1152-word packed halves; the remaining ND axis counts chunks.
        if len(dims) > 3 or any(not 0 < n < 1024 or not 0 < s <= MAX_STRIDE for n, s in dims):
            raise ValueError('dense Adam transfer exceeds shim ND fields')
        if not 1 <= count <= MAX_ITER or count > 1 and not 0 < step <= MAX_STRIDE:
            raise ValueError('dense Adam transfer exceeds shim iteration fields')
        if count > 1:
            dims = ((count, step), *((1, 1),)*(3-len(dims)), *dims)
        return cls(offset, dims)


@dataclass(frozen=True)
class Column:
    count: int
    pmv: tuple[Transfer, ...]
    gradient: tuple[Transfer, ...]
    # Drain legs in core-row order: PMV, F, D per row, same as memtile wire order.
    output: tuple[Transfer, ...]


@dataclass(frozen=True)
class DenseAdamFused:
    k: int
    o: int
    bias: int
    panel: int

    def __post_init__(self):
        if not self.panel:
            raise ValueError('dense Adam requires panel-ordered state')
        if max(self.forward.output_words, self.transposed.output_words) >= REGION_WORDS:
            raise ValueError('dense Adam F/D must each fit below 256 MiB')

    @property
    def forward(self):
        return DensePack(self.k, self.o, 0, self.bias, 2 if self.bias else 0,
                         self.o if self.bias else 0, self.panel)

    @property
    def transposed(self):
        return DensePack(self.k, self.o, 1, 0, panel=self.panel)

    @property
    def key(self):
        return f'dense_adam_k{self.k}_o{self.o}_j{self.bias}_p{self.panel}'

    def _column(self, first, second, width, count):
        in_pmv, in_g, output = [], [], []
        forward, transposed = self.forward, self.transposed
        step = width // 8  # two ci64 strips in panel-ordered state
        for a, c in (first, second):
            ordinal = chunk(a * 64, c * 64, self.k, self.o, self.panel)
            in_pmv.append(Transfer.counted(ordinal*STATE_WORDS+PMV_OFFSET,
                                           ((PAIR_CHUNKS, STATE_WORDS), (3, G_WORDS), (G_WORDS, 1)),
                                           count, step*STATE_WORDS))
            in_g.append(Transfer.counted(ordinal*G_WORDS, ((PAIR_CHUNKS, G_WORDS), (G_WORDS, 1)),
                                         count, step*G_WORDS))
            for row in (a, a+1):
                _, f = forward.offsets(row//2, c, row%2)
                _, d = transposed.offsets(row, c//2, c%2)
                output.extend((
                    Transfer.counted(ordinal*STATE_WORDS+PMV_OFFSET,
                                     ((QUAD_CHUNKS, STATE_WORDS), (3, G_WORDS), (G_WORDS, 1)),
                                     count, step*STATE_WORDS),
                    Transfer.counted(f, ((2, HALF_WORDS//2), (HALF_WORDS//2, 1)),
                                     count, 2*OBJECT_WORDS),
                    Transfer.counted(d, ((2, HALF_WORDS//2), (HALF_WORDS//2, 1)),
                                     count, transposed.reductions*OBJECT_WORDS),
                ))
                ordinal += QUAD_CHUNKS
        # 2 PMV pair sources + 2 G pair sources + 4 rows * 3 drains = 16 shim BDs.
        return Column(count, tuple(in_pmv), tuple(in_g), tuple(output))

    def waves(self):
        """Yield arrays of up to eight column jobs, grouping like BD geometry."""
        strips = self.k // 64
        # A wave needs no more than 64 local ring passes: the shim's 6-bit
        # iteration field is tighter than the four 256-pass queue entries.
        # Keep short one-wave shapes distributed over the columns rather
        # than letting one column count all of their work. If the iteration
        # stride does not fit, replay one strip per parity instead.
        jobs_at_count_one = strips//2 * (self.o//128)
        count_cap = min(MAX_ITER, (jobs_at_count_one+COLS-1)//COLS)
        for width in dict.fromkeys(min(self.panel, self.o-co) for co in range(0, self.o, self.panel)):
            limit = count_cap if max(width//8*STATE_WORDS, self.o//64*OBJECT_WORDS) <= MAX_STRIDE else 1
            pairs_along_k = strips//2
            # Use uniform iteration geometry if the minimum number of BD
            # runs tiles K exactly. E.g. 196 pairs use 4 × 49 rather than
            # 3 × 64 + 4; same number of starts, no short-K BD reinstall.
            n_runs = (pairs_along_k + limit-1)//limit
            if pairs_along_k % n_runs == 0:
                limit = pairs_along_k//n_runs
            panels = range(0, self.o-width+1, self.panel) if width == self.panel else (self.o-width,)
            pairs = width // 128

            def jobs(count, begin, end):
                for co in panels:
                    a = co // 64
                    for c in range(begin, end, 2*count):
                        for pair in range(0, pairs-1, 2):
                            for parity in (0, 1):
                                yield self._column((a+2*pair, c+parity), (a+2*pair+2, c+parity), width, count)
                        if pairs % 2:
                            # For an odd panel pair count, take adjacent ci strips
                            # for the two co128 pairs to keep all four rows active.
                            last = a+2*(pairs-1)
                            yield self._column((last, c), (last, c+1), width, count)

            full, tail = divmod(strips//2, limit)
            end = 2*full*limit
            for count, start, stop in ((limit, 0, end), (tail, end, strips)):
                if not count:
                    continue
                columns = jobs(count, start, stop)
                while wave := tuple(islice(columns, COLS)):
                    yield wave

    def padding(self):
        chunks = self.k*self.o//CHUNK
        if chunks % (COLS*4):
            # K/O are multiples of 128, so the only physical tail is 16
            # chunks. Run one quad per row on one column, with no F/D writes.
            pmv, gradient, output = [], [], []
            for i in range(chunks, chunks+16, PAIR_CHUNKS):
                pmv.append(Transfer.counted(i*STATE_WORDS+PMV_OFFSET,
                                            ((PAIR_CHUNKS,STATE_WORDS),(3,G_WORDS),(G_WORDS,1)),1,0))
                gradient.append(Transfer.counted(i*G_WORDS,((PAIR_CHUNKS,G_WORDS),(G_WORDS,1)),1,0))
                for q in (i, i+QUAD_CHUNKS):
                    output.append(Transfer.counted(q*STATE_WORDS+PMV_OFFSET,
                                                   ((QUAD_CHUNKS,STATE_WORDS),(3,G_WORDS),(G_WORDS,1)),1,0))
            return (Column(1,tuple(pmv),tuple(gradient),tuple(output)),)
        return ()


def dense_optimizer_engine(*, kernel_source=None, opt='-O2', native_conv=False):
    """Standalone optimizer variant: legacy state images need no extra frames or code."""
    from hashlib import sha256
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    from adam import default_aie_kernels, PRM
    from arena_port import ArenaPort, frame_view
    from kernel_declarations import declare_kernels, KernelSpec
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType as T

    engine = 'conv_adam' if native_conv else ENGINE
    quad_bytes=QUAD_IN_BYTES+(QUAD_CHUNKS*FIELD_BYTES if native_conv else 0)
    update='adam_chunk_g32' if native_conv else 'adam_chunk_g16'
    params,packhalf=f'{engine}_params',f'{engine}_pack_half'
    mode_flag='-DCONV_ADAM_ONLY' if native_conv else '-DDENSE_ADAM_ONLY'
    slots = (FrameStorage('in',(quad_bytes//2,),T.BF16), FrameStorage('out',(PMV_BYTES//2,),T.BF16),
             FrameStorage('params',(PRM,),T.F32))
    mem = (FrameStorage('in',(4*quad_bytes,),T.BYTE), FrameStorage('out',(4*QUAD_OUT_BYTES,),T.BYTE))

    def prepare():
        # -Oz outlines vector operations inside the Adam loop; -O2 keeps
        # them in the loop body and also speeds up the two pack_half calls.
        flags = (opt,'-I{include}')
        kernels = declare_kernels(kernel_source or Path(__file__).with_name('adam_kernel.cc'), {
            'quad': np.ndarray[(quad_bytes//2,),np.dtype[bfloat16]],
            'out': np.ndarray[(PMV_BYTES//2,),np.dtype[bfloat16]],
            'prm': np.ndarray[(PRM,),np.dtype[np.float32]], 'i32':np.int32}, {'include':default_aie_kernels()}, (
            KernelSpec(update,('quad','out','prm','i32'),flags+(mode_flag,)),
            KernelSpec(params,('quad','prm'),flags+('-DPARAMS_ONLY',f'-Dadam_params={params}')),
            KernelSpec(packhalf,('quad','out','i32'),flags+('-DPACK_ONLY',f'-Dpack_half={packhalf}')),
        ))
        for kernel in kernels.values():
            kernel.resolve()

        def bind(core, placement, column, row, done):
            from aie.dialects import arith, scf
            from aie.iron.controlflow import range_
            from aie.ir import InsertionPoint, IntegerType
            layout = placement.core.stage(engine)
            ie, iff, _, _, oe, of, _ = core.locks
            inp = ArenaPort(core.arena,layout.frame('in'),iff,ie,core.cursors,0)
            out = ArenaPort(core.arena,layout.frame('out'),oe,of,core.cursors,2)
            def eq(value, constant):
                return arith.cmpi(arith.CmpIPredicate.eq,value,arith.constant(IntegerType.get_signless(32),constant))

            def emit():
                prm = frame_view(core.arena,layout.frame('params'))
                inp.reset(); out.reset()
                mode, rounds = (core.parameters[i] for i in (0,1))
                scalar = scf.IfOp(eq(mode,0),has_else=True)
                with InsertionPoint(scalar.then_block):
                    kernels[params](inp.acquire(1),prm)
                    inp.release(1)
                    scf.yield_([])
                with InsertionPoint(scalar.else_block):
                    for _ in range_(rounds):
                        quad = inp.acquire(1)
                        for i in range_(QUAD_CHUNKS):
                            kernels[update](quad,out.acquire(1),prm,i)
                            out.release(1)
                        pack = scf.IfOp(eq(mode,1))
                        with InsertionPoint(pack.then_block):
                            for transpose in range_(2):
                                kernels[packhalf](quad,out.acquire(1),transpose)
                                out.release(1)
                            scf.yield_([])
                        inp.release(1)
                    scf.yield_([])
            return emit
        return PreparedEngine(tuple(kernels.values()), bind)

    variant = f'{engine}:{opt}'
    if kernel_source is not None:
        variant += ':' + sha256(kernel_source.read_bytes()).hexdigest()[:16]
    return ImageEngine(engine,variant,StageStorage(engine,slots,0x2000),StageStorage(engine,mem,0),64,2,1,prepare)


def emit_fused(program,dma,state,gradient,updated,forward,transposed,spec,complete,*,emit_packs=True,native_conv=False):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_BROADCAST, PACKET_ROWS, lock_value_address
    from dma_program import DmaFrame, DmaLocks, ResidentDmaWave

    array = program.array
    engine='conv_adam' if native_conv else ENGINE
    quad_bytes=QUAD_IN_BYTES+(QUAD_CHUNKS*FIELD_BYTES if native_conv else 0)
    cl = program.placement.core.stage(engine)
    ml = program.placement.memory.stage(engine)
    ci, co = (cl.frame(k).offset for k in ('in','out'))
    mi, mo = (ml.frame(k).offset for k in ('in','out'))

    def write(c,row,lock,value):
        npu_write32(address=lock_value_address(c,row,lock),value=value)

    def dispatch(columns,mode,counts):
        program.select_engine(engine, active=lambda c,r: c < columns)
        for col,cores in enumerate(array.cores):
            for row,core in enumerate(cores):
                core.parameters[0]=mode
                core.parameters[1]=counts[col] if col < columns else 0
                write(col,row+2,6,1)

    # A fixed one-shot scalar broadcast; barrier returns every parameter BD
    # before the 16-descriptor data bank is installed in each shim.
    dispatch(COLS,0,[0]*COLS)
    setup = []
    for col,mem in enumerate(array.memory):
        shim = array.shims[col]
        free,full = mem.locks[:2]
        setup.extend((dma.configure(mem.tile,D.S2MM,4,(DmaFrame(mem.arena,32,mi,locks=DmaLocks(free,full)),)),
                      dma.configure(mem.tile,D.MM2S,0,(DmaFrame(mem.arena,32,mi,packet=(0,PACKET_BROADCAST),
                                                                locks=DmaLocks(full,free)),)),
                      dma.configure(shim,D.MM2S,0,(DmaFrame(gradient,8),))))
        for core in array.cores[col]:
            ie,iff = core.locks[:2]
            setup.append(dma.configure(core.tile,D.S2MM,0,(DmaFrame(core.arena,32,ci,locks=DmaLocks(ie,iff)),)))
    dma.start(*setup)
    complete(tuple(setup))

    def phase(waves,packing):
        counts = [sum(w[col].count for w in waves if col < len(w)) for col in range(COLS)]
        columns = max(map(len,waves))
        dispatch(columns,1 if packing else 2,counts)
        lengths = (PMV_BYTES,)*QUAD_CHUNKS + ((PACK_BYTES,)*2 if packing else ())
        size = sum(lengths)
        rings = [[] for _ in counts]
        for col,mem in enumerate(array.memory[:columns]):
            free,full = mem.locks[:2]
            credits=4 if native_conv else 8
            write(col,1,0,credits)
            def ring(tile,direction,channel,frames):
                rings[col].append(dma.configure_ring(tile,direction,channel,frames))

            # Both ingress DMAs scatter into disjoint fields of each local
            # record. Each contributes four readiness credits. The first
            # row takes five to prove both arrivals; the rest take one each.
            # Only the last row returns the slab's eight free credits.
            chunks = 4*QUAD_CHUNKS
            if native_conv:
                ring(mem.tile,D.S2MM,4,(DmaFrame(mem.arena,4*quad_bytes,mi,locks=DmaLocks(free,full,4,4)),))
            else:
                for channel,offset,length,dims in (
                        (4,0,PMV_BYTES,((chunks,INPUT_BYTES),(3,FIELD_BYTES),(FIELD_BYTES,1))),
                        (5,PMV_BYTES,FIELD_BYTES,((chunks,INPUT_BYTES),(FIELD_BYTES,1)))):
                    ring(mem.tile,D.S2MM,channel,(DmaFrame(mem.arena,chunks*length,mi+offset,
                                                         locks=DmaLocks(free,full,4,4),dimensions=dims),))
            ring(mem.tile,D.MM2S,0,tuple(DmaFrame(mem.arena,quad_bytes,mi+row*quad_bytes,
                                          packet=(0,PACKET_ROWS[row]),
                                          locks=DmaLocks(full,free,credits-3 if row==0 else 1,credits if row==3 else 0))
                                        for row in range(4)))
            for row,core in enumerate(array.cores[col]):
                ie,iff,_,_,oe,of,_ = core.locks
                mf,md = mem.locks[2+2*row:4+2*row]
                write(col,1,2+2*row,len(lengths))
                write(col,row+2,4,1)
                ring(core.tile,D.S2MM,0,(DmaFrame(core.arena,quad_bytes,ci,locks=DmaLocks(ie,iff)),))
                ring(core.tile,D.MM2S,0,tuple(DmaFrame(core.arena,n,co,locks=DmaLocks(of,oe)) for n in lengths))
                at = mo+row*size
                legs = []
                for n in lengths:
                    legs.append(DmaFrame(mem.arena,n,at,locks=DmaLocks(mf,md)))
                    at += n
                ring(mem.tile,D.S2MM,row,tuple(legs))
            ring(mem.tile,D.MM2S,1,tuple(DmaFrame(mem.arena,size,mo+row*size,
                                               locks=DmaLocks(mem.locks[3+2*row],mem.locks[2+2*row],len(lengths),len(lengths)))
                                        for row in range(4)))

        def frame(bo,transfer,offset=0):
            dims = transfer.dimensions
            return DmaFrame(bo,prod(n for n,_ in dims[-3:]),offset+transfer.offset,dimensions=dims)

        # A partial array wave leaves the other columns' shim banks intact.
        # Patch/start every active column before consuming the drain tokens.
        residents = [ResidentDmaWave(dma) for _ in range(columns)]
        progress = [0]*columns
        queued = [0]*columns
        for wave in waves:
            for col,job in enumerate(wave):
                shim = array.shims[col]
                need = progress[col] + job.count
                if need > queued[col]:
                    # The local rings have invariant geometry/addresses. Use
                    # the whole repeat field across successive shim waves.
                    # A shim wave spans <=64 passes, so at most the previous
                    # entry and one new entry can be live on a local queue.
                    end = min(counts[col], queued[col] + DMA_QUEUE_MAX_PASSES)
                    for task in rings[col]:
                        dma.queue_ring(task, end - queued[col])
                    queued[col] = end
                targets = (updated,forward,transposed) if packing else (updated,)
                launches = [
                    (shim,D.S2MM,0,tuple(frame(targets[i%len(targets)],x) for i,x in enumerate(job.output)),job.count-1,True),
                    (shim,D.MM2S,0,tuple(frame(state,x) for x in job.pmv),job.count-1,False)]
                if job.gradient:
                    launches.append((shim,D.MM2S,1,tuple(frame(gradient,x,REGION_WORDS) for x in job.gradient),job.count-1,False))
                residents[col].launch(launches, (0,), synchronize=False)
            for col,job in enumerate(wave):
                residents[col].fence()
                progress[col] += job.count
                for task in rings[col]:
                    dma.ring_progress(task,progress[col])
        for resident in residents:
            resident.finish()
        complete(tuple(task for tasks in rings for task in tasks))

    work = tuple(spec.waves())
    if not emit_packs:
        # Timing control: retain the exact same PMV/G core mapping and
        # counted rounds, but do not produce or transfer F/D.
        work = tuple(tuple(Column(j.count,j.pmv,j.gradient,j.output[::3]) for j in wave) for wave in work)
    phase(work,emit_packs)
    if tail := spec.padding():
        phase((tail,),False)
