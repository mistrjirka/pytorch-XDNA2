"""Byte-arena Float cast and MSE frame engine."""
from dataclasses import dataclass
from stage_storage import FrameStorage, StageStorage, StorageType, require_integer
from float_bf16_rows import emit_bf16_rows

INPUT_BYTES = 4096
CORE_OUTPUT_BYTES = 1024
LOSS_RTP_LAYOUT = {'legacy_and_loss':range(27), 'bias_counts':range(27,31),
                   'column_nchw':range(31,38), 'bf16_panel_parity':range(38,40)}
_loss_words = [i for group in LOSS_RTP_LAYOUT.values() for i in group]
if sorted(_loss_words) != list(range(len(_loss_words))):
    raise ValueError('loss RTP slots must be contiguous and disjoint')
LOSS_RTP_WORDS = len(_loss_words)


def loss_dispatch_words(params):
    # use_write_rtp buffers are written only from the runtime sequence;
    # worker-side assignments emit host-only aiex.npu.rtp_write ops.
    if len(params)>LOSS_RTP_WORDS:
        raise ValueError('Float loss RTP exceeds its worker ABI')
    return (*params, *((0,)*(LOSS_RTP_WORDS-len(params))))
OUTPUT_BYTES = 4 * CORE_OUTPUT_BYTES
ADD_VALUES = CORE_OUTPUT_BYTES // 2
CORE = StageStorage('float_loss', (FrameStorage('in', (INPUT_BYTES,), StorageType.BYTE, 2),
                                   FrameStorage('out', (CORE_OUTPUT_BYTES,), StorageType.BYTE, 2)), 2048)
MEMORY = StageStorage('float_loss', (FrameStorage('in', (INPUT_BYTES,), StorageType.BYTE, 2),
                                     FrameStorage('out', (OUTPUT_BYTES,), StorageType.BYTE, 2)), 0)

@dataclass(frozen=True)
class FloatLoss:
    tasks: int
    def __post_init__(self):
        require_integer(self.tasks, 'float loss task count')
        # Any task count streams: the DMA below replays one template per
        # 256-frame wave (one queue entry per standing ring).
        if self.tasks > 1 << 24:
            raise ValueError('float loss task count exceeds the stream ABI')
    @property
    def key(self): return f'float_loss_n{self.tasks}'


@dataclass(frozen=True)
class FloatElementwise(FloatLoss):
    @property
    def key(self): return f'float_elementwise_n{self.tasks}'


@dataclass(frozen=True)
class FloatSigmoid(FloatLoss):
    # Sigmoid/log-sigmoid maps. Same frame layouts and ABI as
    # FloatElementwise; a separate family (and translation unit) so only
    # images whose streams use these modes link the vector exp/log1p/
    # divide code. Scalar modes stay on float_elementwise and keep the
    # exact scalar loop.
    @property
    def key(self): return f'float_sigmoid_n{self.tasks}'


@dataclass(frozen=True)
class FloatDivOut:
    div_out: int

    def __post_init__(self):
        require_integer(self.div_out, 'Float scalar divide output count')
        if self.div_out > 1 << 19:
            raise ValueError('Float scalar divide exceeds the bound of the existing Float route')

    @property
    def key(self): return f'float_elementwise_div_out_{self.div_out}'


@dataclass(frozen=True)
class FloatBN(FloatLoss):
    def __post_init__(self):
        require_integer(self.tasks, 'tracked BatchNorm task count')
        # The statistics layout holds 128 channels (two per frame). An entire
        # BN fits in a finite two-slot ring: up to 32 passes, repeat <= 255.
        if self.tasks > 64:
            raise ValueError('tracked BatchNorm statistics contain at most 128 channels')

    @property
    def key(self): return f'float_bn_n{self.tasks}'


_BINARY_KERNELS = {
    'add': 'bf16_add_stream_frame',
    'threshold': 'bf16_threshold_backward_stream_frame',
}


def _engine(name, kernel_file, symbol, fragments=(), vector_sigmoid=False):
    from pathlib import Path
    import numpy as np
    from shared_program import ImageEngine, PreparedEngine
    def prepare():
        from aie.dialects.aie import LockAction, use_lock
        from aie.iron.controlflow import range_
        from arena_port import ArenaPort,frame_view
        from kernel_declarations import KernelSpec, declare_kernels
        specs = (KernelSpec(symbol, ('input', 'output'), ('-Oz',)),) if symbol and (name!='float_loss' or 'frame' in fragments) else ()
        divide_out = name == 'float_elementwise'
        if divide_out:
            specs += (KernelSpec('float_elementwise_div_fill', ('input','output','i32'), ('-Oz',)),)
        bias = name == 'float_loss' and 'bias' in fragments
        binaries = tuple(f for f in ('add', 'threshold') if f in fragments) if name == 'float_loss' else ()
        widen = name == 'float_loss' and 'legacy_widen' in fragments
        reducing = name == 'float_reduce'
        reduce_handlers = ('bf16', 'blocked', 'float', 'norm', 'stats')
        map_handlers = ('bf16_map', 'blocked_map', 'edge', 'map', 'relu', 'cast')
        reductions = reducing and any(f in fragments for f in reduce_handlers)
        maps = reducing and any(f in fragments for f in map_handlers)
        mean = name == 'float_mean'
        streaming = bias or binaries or widen or reducing or mean
        if mean:
            specs = (KernelSpec('float_mean_stream_begin', ('output',), ('-Oz',)),
                     KernelSpec('float_mean_stream_accumulate', ('input', 'output', 'i32', 'i32'), ('-Oz',)))
        for family in binaries:
            specs += (KernelSpec(_BINARY_KERNELS[family], ('input', 'rhs', 'output', 'i32'), ('-Oz',)),)
        if widen:
            specs += (KernelSpec('bf16_adam_widen_stream_frame', ('input', 'output'), ('-Oz',)),)
        if bias:
            specs += (KernelSpec('bf16_column_sum_begin', ('output', 'i32'), ('-Oz',)),
                      KernelSpec('bf16_column_sum_step', ('input', 'output') + ('i32',)*6, ('-Oz',)),
                      KernelSpec('bf16_column_sum_finish', ('output', 'i32'), ('-Oz',)),
                      KernelSpec('bf16_column_sum_drain', ('input', 'output', 'i32'), ('-Oz',)),
                      KernelSpec('bf16_column_sum_nchw_step', ('input', 'output') + ('i32',)*5, ('-Oz',)),
                      KernelSpec('bf16_column_sum_nchw_combine', ('input', 'output', 'i32'), ('-Oz',)))
        if reductions:
            specs += (KernelSpec('loss_reduce_begin', ('output',), ('-Oz',)),
                      KernelSpec('loss_reduce_step', ('input','rhs','output')+('i32',)*5, ('-Oz',)),
                      KernelSpec('loss_reduce_finish', ('output','i32','i32'), ('-Oz',)))
            if 'blocked' in fragments:
                specs += (KernelSpec('loss_reduce_blocked', ('input','rhs','output','deferred')+('i32',)*4, ('-Oz',)),)
        if maps:
            specs += (KernelSpec('loss_map_frame', ('input','rhs','output','input')+('i32',)*6, ('-Oz',)),)
        cast_only = reducing and fragments == ('cast',)
        if cast_only:
            specs = (KernelSpec('loss_cast_frame', ('input','output','i32','i32'), ('-Oz',)),)
        extra_flags = None
        # Even a frame-only object must not export the separate mean/reduce
        # providers' symbols when the catalogue combines their engines.
        if streaming or name == 'float_loss':
            variant = '-DXDNA_FLOAT_REDUCE_ONLY' if reducing else '-DXDNA_FLOAT_MEAN_ONLY' if mean else '-DXDNA_FLOAT_TRANSPORT_ONLY'
            flags=(variant,)
            if name=='float_loss':
                if 'frame' not in fragments:flags+=('-DXDNA_FLOAT_NO_FRAME',)
                flags += ('-DXDNA_FLOAT_SELECT_ROWS',) + tuple('-DXDNA_FLOAT_' + f.upper() for f in fragments if f != 'frame')
            extra_flags = {spec.symbol: flags for spec in specs}
        if reducing:
            import aie
            include = Path(aie.__file__).resolve().parents[2] / 'include' / 'aie_kernels'
            # The vector switch only changes loss_reduce_step's body; every
            # entry point must refer to this one build of the translation unit.
            flags=(variant,'-DXDNA_REDUCE_SELECT')+tuple('-DXDNA_REDUCE_'+f.upper() for f in fragments)
            if not reductions: flags += ('-DXDNA_REDUCE_NO_SUM',)
            if not maps or cast_only: flags += ('-DXDNA_REDUCE_NO_MAP',)
            if 'norm' in fragments:flags+=('-DXDNA_NORM_VECTOR',f'-I{include}')
            extra_flags={spec.symbol:flags for spec in specs}
        if vector_sigmoid:
            # Sigmoid/log-sigmoid vector path. Only this engine's object
            # defines FLOAT_SIGMOID_VECTOR; other frame users keep the
            # exact scalar loop and their prior code size.
            extra_flags = {spec.symbol: ('-DFLOAT_SIGMOID_VECTOR',) for spec in specs}
        kernels = declare_kernels(Path(__file__).with_name(kernel_file),
            {'input': np.ndarray[(INPUT_BYTES,), np.dtype[np.int8]],
             'output': np.ndarray[(CORE_OUTPUT_BYTES,), np.dtype[np.int8]],
             'rhs': np.ndarray[(CORE_OUTPUT_BYTES,), np.dtype[np.int8]],
             'deferred': np.ndarray[(8192,), np.dtype[np.int8]], 'i32': np.int32}, {}, specs,
            extra_flags=extra_flags)
        for kernel in kernels.values(): kernel.resolve()
        def bind(binding, placement, column, row, done):
            layout = placement.core.stage(name)
            ie, iff, de, df, oe, of, ready = binding.locks
            source = ArenaPort(binding.arena, layout.frame('in'), iff, ie, binding.cursors, 0)
            target = ArenaPort(binding.arena, layout.frame('out'), oe, of, binding.cursors, 2)
            rhs = (ArenaPort(binding.arena, layout.frame('second'), df, de, binding.cursors, 1)
                   if reducing and not cast_only or binaries else None)
            def emit():
                source.reset(); target.reset()
                if widen:
                    for _ in range_(binding.parameters[8]):
                        source.wait(); target.wait()
                        kernels['bf16_adam_widen_stream_frame'](frame_view(binding.arena,layout.frame('in')),
                                                              frame_view(binding.arena,layout.frame('out')))
                        use_lock(ie,LockAction.Release,value=1)
                        use_lock(of,LockAction.Release,value=1)
                if divide_out and row == 0:
                    from aie.dialects import arith, scf
                    from aie.extras.dialects.arith import constant
                    from aie.ir import InsertionPoint, IntegerType
                    i32 = IntegerType.get_signless(32)
                    divisor = binding.parameters[2]
                    direct = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, divisor, constant(0,i32)),has_else=False)
                    with InsertionPoint(direct.then_block):
                        source.wait()
                        target.wait()
                        kernels['float_elementwise_div_fill'](frame_view(binding.arena, layout.frame('in')),
                            frame_view(binding.arena, layout.frame('out')), divisor)
                        use_lock(of, LockAction.Release, value=1)
                        for _ in range_(arith.subi(binding.parameters[1], constant(1,i32))):
                            target.wait()
                            use_lock(of, LockAction.Release, value=1)
                        use_lock(ie, LockAction.Release, value=1)
                        scf.yield_([])
                if symbol in kernels:
                    frames = binding.parameters[0]
                    if streaming:
                        from aie.dialects import arith
                        from aie.extras.dialects.arith import constant
                        from aie.ir import IntegerType
                        i32 = IntegerType.get_signless(32)
                        zero = constant(0,i32)
                        frames = arith.select(arith.cmpi(arith.CmpIPredicate.slt,frames,zero),zero,frames)
                    # emit_float_loss queues one slot-zero BD per frame.
                    # Other handlers in this stage may use both storage slots;
                    # do not advance their ArenaPort cursors in frame mode.
                    for _ in range_(frames):
                        source.wait(); target.wait()
                        kernels[symbol](frame_view(binding.arena, layout.frame('in')),
                                        frame_view(binding.arena, layout.frame('out')))
                        use_lock(ie, LockAction.Release, value=1)
                        use_lock(of, LockAction.Release, value=1)
                if bias:
                    from aie.dialects import arith
                    from aie.extras.dialects.arith import constant
                    from aie.ir import IntegerType
                    i32=IntegerType.get_signless(32)
                    p=binding.parameters
                    # One independently computed FP32 pair per original frame.
                    # The drains restore global frame order before the combine.
                    for i in range_(p[21]):
                        ordinal=arith.addi(p[22],arith.muli(arith.index_cast(i32,i),p[23]))
                        plane=arith.divui(ordinal,p[30])
                        ordinal=arith.subi(ordinal,arith.muli(plane,p[30]))
                        batch=arith.divui(ordinal,p[24])
                        frame_index=arith.subi(ordinal,arith.muli(batch,p[24]))
                        skip=arith.andi(batch,p[36])
                        source.reset();target.reset()
                        inp=source.acquire(1);out=target.acquire(1)
                        kernels['bf16_column_sum_begin'](out,constant(2,i32))
                        kernels['bf16_column_sum_nchw_step'](inp,out,p[34],arith.muli(frame_index,p[34]),skip,p[37],p[35])
                        source.release(1);target.release(1)
                    # Raster bias shards independent channels, not rows.
                    # Thus every output lane sees its original row order.
                    for _ in range_(p[31]):
                        out=target.acquire(1)
                        kernels['bf16_column_sum_begin'](out,constant(2,i32))
                        step=kernels['bf16_column_sum_step']
                        for i in range_(p[32]):
                            source.reset()
                            inp=source.acquire(1)
                            step(inp,out,constant(2,i32),p[13],arith.muli(arith.index_cast(i32,i),p[13]),p[16],p[17],p[18])
                            source.release(1)
                        tail=arith.extui(i32,arith.cmpi(arith.CmpIPredicate.ne,p[33],constant(0,i32)))
                        for _ in range_(tail):
                            source.reset()
                            inp=source.acquire(1)
                            step(inp,out,constant(2,i32),p[33],arith.muli(p[32],p[13]),p[16],p[17],p[18])
                            source.release(1)
                        narrow=arith.extui(i32,arith.cmpi(arith.CmpIPredicate.ne,p[35],constant(0,i32)))
                        for _ in range_(narrow):kernels['bf16_column_sum_finish'](out,p[35])
                        target.release(1)
                if reducing or mean or binaries or (bias and column == row == 0):
                    from aie.extras.dialects.arith import constant
                    from aie.ir import IntegerType
                    i32 = IntegerType.get_signless(32)
                    p = binding.parameters
                    if rhs is not None:
                        rhs.reset()
                    from aie.dialects import arith, scf
                    from aie.ir import InsertionPoint
                    if mean:
                        step = kernels['float_mean_stream_accumulate']
                        for _ in range_(binding.parameters[1]):
                            out = target.acquire(1)
                            kernels['float_mean_stream_begin'](out)
                            for _ in range_(binding.parameters[2]):
                                source.reset()
                                inp = source.acquire(1)
                                step(inp, out, constant(FloatMeanStream.step, i32), constant(0, i32))
                                source.release(1)
                            tail=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[3],constant(0,i32)))
                            with InsertionPoint(tail.then_block):
                                source.reset()
                                inp = source.acquire(1)
                                step(inp, out, p[3], p[4])
                                source.release(1); scf.yield_([])
                            target.release(1)
                    if binaries:
                        def binary_frame(n):
                            source.wait(); rhs.wait(); target.wait()
                            x,y,z=(frame_view(binding.arena,layout.frame(name)) for name in ('in','second','out'))
                            if len(binaries) == 1:
                                kernels[_BINARY_KERNELS[binaries[0]]](x, y, z, n)
                            else:
                                select = arith.cmpi(arith.CmpIPredicate.eq, p[20], constant(1, i32))
                                branch = scf.IfOp(select, has_else=True)
                                with InsertionPoint(branch.then_block):
                                    kernels[_BINARY_KERNELS['threshold']](x, y, z, n)
                                    scf.yield_([])
                                with InsertionPoint(branch.else_block):
                                    kernels[_BINARY_KERNELS['add']](x, y, z, n)
                                    scf.yield_([])
                            for lock in (ie,de,of):use_lock(lock,LockAction.Release,value=1)
                        for i in range_(arith.addi(p[5], p[6])):
                            full = arith.cmpi(arith.CmpIPredicate.ult, arith.index_cast(i32, i), p[5])
                            binary_frame(arith.select(full, constant(ADD_VALUES, i32), p[7]))
                    if bias and column == row == 0:
                        from aie.dialects.arith import index_cast, muli
                        p = binding.parameters
                        def reset_fixed(port, flag):
                            reset=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,flag,constant(0,i32)),has_else=False)
                            with InsertionPoint(reset.then_block):
                                port.reset();scf.yield_([])
                        fixed_rows=arith.andi(p[19],constant(256,i32))
                        def sum_plane(active):
                            reset_fixed(target,fixed_rows)
                            out = target.acquire(1)
                            kernels['bf16_column_sum_begin'](out, p[11])
                            step = kernels['bf16_column_sum_step']
                            for i in range_(p[12]):
                                reset_fixed(source,fixed_rows)
                                inp = source.acquire(1)
                                step(inp, out, p[11], p[13], muli(index_cast(i32, i), p[13]), p[16], p[17], p[18])
                                source.release(1)
                            for _ in range_(p[14]):
                                reset_fixed(source,fixed_rows)
                                inp = source.acquire(1)
                                step(inp, out, p[11], p[15], muli(p[12], p[13]), p[16], p[17], p[18])
                                source.release(1)
                            kernels['bf16_column_sum_finish'](out, active)
                            target.release(1)
                        for _ in range_(p[9]): sum_plane(p[11])
                        for _ in range_(p[10]): sum_plane(arith.andi(p[19],constant(255,i32)))
                        # Stage 2: each input chunk is a consecutive piece
                        # of the ordinal stream; retain one carry per plane.
                        for plane_index in range_(p[25]):
                            paired=arith.cmpi(arith.CmpIPredicate.ult,index_cast(i32,plane_index),p[28])
                            chunks=arith.select(paired,p[26],p[27])
                            lanes=arith.select(paired,constant(2,i32),constant(1,i32))
                            target.reset()
                            out=target.acquire(1)
                            kernels['bf16_column_sum_begin'](out,constant(2,i32))
                            for _ in range_(chunks):
                                source.reset()
                                inp=source.acquire(1)
                                kernels['bf16_column_sum_nchw_combine'](inp,out,p[38])
                                source.release(1)
                            kernels['bf16_column_sum_finish'](out,lanes)
                            target.release(1)
                        for _ in range_(p[39]):
                            source.reset();target.reset()
                            inp=source.acquire(1);out=target.acquire(1)
                            kernels['bf16_column_sum_drain'](inp,out,p[38])
                            source.release(1);target.release(1)
                    if cast_only:
                        full, width, tail = p[23],p[24],p[25]
                        has_tail=arith.cmpi(arith.CmpIPredicate.ne,tail,constant(0,i32))
                        for i in range_(arith.addi(full,arith.extui(i32,has_tail))):
                            n=arith.select(arith.cmpi(arith.CmpIPredicate.slt,arith.index_cast(i32,i),full),width,tail)
                            inp=source.acquire(1); out=target.acquire(1)
                            kernels['loss_cast_frame'](inp,out,n,p[22])
                            source.release(1);target.release(1)
                    elif reductions:
                        def reduce_frame(out,n,i):
                            fixed=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[28],constant(0,i32)))
                            with InsertionPoint(fixed.then_block):
                                source.reset(); rhs.reset(); scf.yield_([])
                            ordinal=arith.addi(p[27],arith.muli(i,arith.select(
                                arith.cmpi(arith.CmpIPredicate.eq,p[28],constant(0,i32)),constant(1,i32),p[28])))
                            src = source.acquire(1)
                            binary = arith.andi(arith.cmpi(arith.CmpIPredicate.ne,
                                                arith.andi(p[22],constant(255,i32)),constant(14,i32)),
                                arith.ori(arith.cmpi(arith.CmpIPredicate.slt,p[22],constant(3,i32)),
                                          arith.cmpi(arith.CmpIPredicate.sgt,p[22],constant(4,i32))))
                            binary=arith.andi(binary,arith.cmpi(arith.CmpIPredicate.ne,p[29],constant(2,i32)))
                            wait = scf.IfOp(binary,has_else=False)
                            with InsertionPoint(wait.then_block):
                                rhs.wait();scf.yield_([])
                            def ordinary():
                                kernels['loss_reduce_step'](src,rhs.current(),out,n,p[22],ordinal,p[38],p[39])
                            if 'blocked' in fragments:
                                blocked=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,arith.andi(p[39],constant(16,i32)),constant(0,i32)),has_else=True)
                                with InsertionPoint(blocked.then_block):
                                    stash=frame_view(binding.arena,layout.frame('bf16_deferred'))
                                    kernels['loss_reduce_blocked'](src,rhs.current(),out,stash,arith.shrui(p[22],constant(8,i32)),ordinal,p[38],p[39])
                                    scf.yield_([])
                                with InsertionPoint(blocked.else_block):
                                    ordinary(); scf.yield_([])
                            else:
                                ordinary()
                            release = scf.IfOp(binary,has_else=False)
                            with InsertionPoint(release.then_block):
                                rhs.release(1);scf.yield_([])
                            source.release(1)
                        for _ in range_(arith.andi(p[21],constant(1,i32))):
                            out = target.acquire(1)
                            kernels['loss_reduce_begin'](out)
                            from aie.dialects.arith import index_cast
                            for i in range_(p[23]): reduce_frame(out,p[24],index_cast(i32,i))
                            tail=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[25],constant(0,i32)))
                            with InsertionPoint(tail.then_block):
                                reduce_frame(out,p[25],p[23]); scf.yield_([])
                            bf16_partial=arith.andi(arith.cmpi(arith.CmpIPredicate.eq,p[29],constant(1,i32)),
                                arith.cmpi(arith.CmpIPredicate.eq,arith.andi(p[22],constant(255,i32)),constant(5,i32)))
                            finish=scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq,bf16_partial,constant(0,IntegerType.get_signless(1))))
                            with InsertionPoint(finish.then_block):
                                mode=arith.select(arith.cmpi(arith.CmpIPredicate.eq,p[29],constant(1,i32)),constant(1,i32),p[22])
                                kernels['loss_reduce_finish'](out,mode,p[26]); scf.yield_([])
                            target.release(1)
                    if maps and not cast_only:
                        for _ in range_(arith.shrui(p[21],constant(1,i32))):
                            saved=source.current()
                            kind=arith.andi(p[22],constant(255,i32))
                            seeded=arith.andi(arith.cmpi(arith.CmpIPredicate.sge,kind,constant(7,i32)),
                                              arith.cmpi(arith.CmpIPredicate.sle,kind,constant(9,i32)))
                            ready=scf.IfOp(seeded,has_else=False)
                            with InsertionPoint(ready.then_block):
                                source.wait();source.release(1);source.reset();scf.yield_([])
                            def map_frame(n,i):
                                # BF16 row packets use a single fixed slot per port.
                                # RTP 27/28 carry the global frame base/stride.
                                fixed=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[28],constant(0,i32)))
                                with InsertionPoint(fixed.then_block):
                                    source.reset(); rhs.reset(); target.reset(); scf.yield_([])
                                x=source.acquire(1); out=target.acquire(1)
                                binary=arith.andi(arith.cmpi(arith.CmpIPredicate.ne,kind,constant(12,i32)),
                                                  arith.andi(arith.cmpi(arith.CmpIPredicate.ne,kind,constant(13,i32)),
                                                            arith.cmpi(arith.CmpIPredicate.ult,kind,constant(16,i32))))
                                branch=scf.IfOp(binary,has_else=False)
                                with InsertionPoint(branch.then_block):
                                    rhs.wait();scf.yield_([])
                                stride=arith.select(arith.cmpi(arith.CmpIPredicate.eq,p[28],constant(0,i32)),constant(1,i32),p[28])
                                ordinal=arith.addi(p[27],arith.muli(i,stride))
                                kernels['loss_map_frame'](x,rhs.current(),out,saved,n,p[22],p[26],ordinal,p[38],p[39])
                                release=scf.IfOp(binary,has_else=False)
                                with InsertionPoint(release.then_block):
                                    rhs.release(1);scf.yield_([])
                                source.release(1);target.release(1)
                            from aie.dialects.arith import index_cast
                            for i in range_(p[23]): map_frame(p[24],index_cast(i32,i))
                            tail=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[25],constant(0,i32)),has_else=False)
                            with InsertionPoint(tail.then_block):
                                map_frame(p[25],p[23]);scf.yield_([])
            return emit
        return PreparedEngine(tuple(kernels.values()), bind)
    extra = (FrameStorage('second', (CORE_OUTPUT_BYTES,), StorageType.BYTE, 2),) if name in ('float_loss', 'float_reduce', 'float_mean') else ()
    # Only the blocked BF16 reduction carries a second pixel across
    # channel blocks. Other fragments must not reserve its 8 KiB buffer.
    deferred=(FrameStorage('bf16_deferred',(8192,),StorageType.BYTE,1),) if name=='float_reduce' and 'blocked' in fragments else ()
    core = StageStorage(name, CORE.frames + extra + deferred, CORE.stack_bytes)
    # Four row packets share a memory-tile slot; core RHS slots stay 1 KiB.
    memory_extra = (FrameStorage('second', (OUTPUT_BYTES,), StorageType.BYTE, 2),) if name == 'float_reduce' else extra
    mem_frames = MEMORY.frames
    if name in ('float_elementwise', 'float_sigmoid') or (name == 'float_loss' and 'frame' in fragments):
        mem_frames += (FrameStorage('frame_ingress', (4 * INPUT_BYTES,), StorageType.BYTE),)
    if name=='float_reduce' and 'edge' in fragments:
        # Odd-planar gathers can carry two bytes of padding per value.
        mem_frames = (FrameStorage('in',(2*INPUT_BYTES,),StorageType.BYTE,2), mem_frames[1])
    memory = StageStorage(name, mem_frames + memory_extra, MEMORY.stack_bytes)
    variant=(f'{name}-split-v1' if extra else f'{name}-frame-v1')+('+'+'+'.join(fragments) if fragments else '')
    return ImageEngine(name, variant,
                       core, memory, 160 if extra else 64, LOSS_RTP_WORDS if extra else 3 if name in ('float_elementwise', 'float_sigmoid') else 1, 2, prepare)


@dataclass(frozen=True)
class FloatMeanStream:
    reduce_mean: int

    def __post_init__(self):
        require_integer(self.reduce_mean, 'Float mean value count')
        if self.reduce_mean > 0xffffffff:
            raise ValueError('Float mean value count exceeds the stream ABI')

    @property
    def key(self): return f'float_mean_mean{self.reduce_mean}'

    step = INPUT_BYTES//(4*4)  # four workers must fit in one memory-tile slot

    @property
    def reduce_values(self): return self.reduce_mean

    def lengths(self,n): return (4*n,)

    @property
    def parts(self):
        full, tail = divmod(self.reduce_mean - 1, self.step)
        return full, tail + 1


def emit_float_mean(program,dma,source,target,spec,partials,complete):
    # The FP32 mean uses deterministic worker subtotals for a given shape
    # and plan. The soft-float reference follows the same worker order; this
    # is not an ordered fold over the old single-worker frame sums.
    from loss_reduce_stream import _emit_flat_reduce
    _emit_flat_reduce(program,dma,source,None,target,spec,complete,partials,engine='float_mean')


@dataclass(frozen=True)
class Bf16AddStream:
    bf16_add: int

    def __post_init__(self):
        require_integer(self.bf16_add, 'BF16 add value count')
        if self.bf16_add > 0xffffffff:
            raise ValueError('BF16 add value count exceeds the stream ABI')

    @property
    def key(self): return f'float_loss_bf16add{self.bf16_add}'

    @property
    def bytes(self): return ((self.bf16_add + 1) // 2) * 4


@dataclass(frozen=True)
class Bf16AdamWidenStream:
    bf16_adam_widen: int

    def __post_init__(self):
        require_integer(self.bf16_adam_widen, 'BF16 Adam widen value count')
        if self.bf16_adam_widen > 0xffffffff or self.bf16_adam_widen % 1024:
            raise ValueError('BF16 Adam widen needs complete physical Adam chunks')

    @property
    def key(self): return f'float_loss_bf16adamwiden{self.bf16_adam_widen}'

    @property
    def bytes(self): return self.bf16_adam_widen * 2

    @property
    def destination_bytes(self): return (self.bf16_adam_widen // 1024 - 1) * 10240 + 4096


@dataclass(frozen=True)
class Bf16ThresholdBackwardStream:
    bf16_threshold_backward: str

    @property
    def geometry(self):
        fields = tuple(int(x) for x in self.bf16_threshold_backward.split('x'))
        if len(fields) != 5:
            raise ValueError('BF16 threshold backward needs frames, planes and three byte strides')
        frames, planes, *strides = fields
        if frames < 2 or frames % 2 or planes < 1 or frames * planes * CORE_OUTPUT_BYTES > 1 << 28:
            raise ValueError('BF16 threshold backward cannot align the plane to the DMA ring')
        if any(s % 4 or s < frames * CORE_OUTPUT_BYTES or
               (planes - 1) * s + frames * CORE_OUTPUT_BYTES > 1 << 28 for s in strides):
            raise ValueError('BF16 threshold backward plane exceeds the shim raster layout')
        return fields

    @property
    def key(self): return f'float_loss_bf16threshold{self.bf16_threshold_backward}'

    @property
    def extents(self):
        frames, planes, *strides = self.geometry
        return tuple((planes - 1) * s + frames * CORE_OUTPUT_BYTES for s in strides)


def emit_bf16_adam_widen_columns(program, dma, source, target, spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from column_workers import split_range
    from dma_program import ResidentDmaWave
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch
    array=program.array
    chunks,rem=divmod(spec.bf16_adam_widen,1024)
    assert not rem and chunks
    ranges=split_range(chunks,min(chunks,len(array.cores)))
    used=range(len(ranges))
    program.select_engine('float_loss',active=lambda c,r:c<len(ranges))
    output_depth(array,1,columns=used)
    for c in used:
        for r in range(4): npu_write32(address=lock_value_address(c,r+2,0),value=1)
    # Four independent 256-value pieces own the four wordslices of G.
    start_dispatch(array,lambda c,r:loss_dispatch_words((0,)*8+(len(ranges[c]),)) if c<len(ranges) else ())
    banks=[row_rings(program,dma,c,4,(512,),1024,stage='float_loss') for c in used]
    cap=1023  # shim wrap field is stricter than the 4×256 local queue
    resident=ResidentDmaWave(dma)
    for first in range(0,max(map(len,ranges)),cap):
        specs,sinks,progress=[],[],[]
        for c,part in enumerate(ranges):
            n=min(cap,len(part)-first)
            if n<=0:continue
            at=part.start+first
            shim=array.shims[c]
            specs.append((shim,D.MM2S,0,(frame(source,n*2048,at*2048),),0,False))
            sinks.append(len(specs))
            specs.append((shim,D.S2MM,0,(frame(target,n*4096,at*10240,
                                               dims=((n,10240),(8,512),(512,1))),),0,True))
            for ring in banks[c]:dma.queue_ring(ring,n)
            progress.append((c,first+n))
        resident.launch(specs,sinks)
        for c,done in progress:
            for ring in banks[c]:dma.ring_progress(ring,done)
    resident.finish()
    dma.free_synced([ring for bank in banks for ring in bank])
    for c in used:
        npu_write32(address=lock_value_address(c,1,0),value=2*INPUT_PARTS)
        for r in range(4): npu_write32(address=lock_value_address(c,r+2,0),value=2)


@dataclass(frozen=True)
class Bf16ColumnSumStream:
    bf16_column_sum: str

    @property
    def geometry(self):
        fields = self.bf16_column_sum.split('x')
        if len(fields) != 9 or any(not part.isascii() or not part.isdecimal() for part in fields):
            raise ValueError('invalid BF16 column sum descriptor')
        return tuple(map(int, fields))

    @property
    def compact(self):
        if self.geometry[4:] != (0,0,0,0,0):
            return None
        from column_bias_nchw import CompactNchw
        return CompactNchw(*self.geometry[:4])

    def __post_init__(self):
        if self.compact:
            return
        n,c,h,w,pitch,rows,lanes,plane,group = self.geometry
        if not all((n,c,h,w,pitch,rows)) or lanes not in (64,128) or plane%2 or group%2:
            raise ValueError('invalid BF16 column sum geometry')
        planes = (c+lanes-1)//lanes
        if group:
            from dense_sample_order import GROUP as group_rows, LANES as group_lanes, panel_groups
            panel_rows = panel_groups((n+group_rows-1)//group_rows)*group_rows
            panel_plane = panel_rows*group_lanes
            if (h,w,pitch,rows,lanes,plane,group) != (1,panel_rows,panel_rows,panel_rows,group_lanes,panel_plane,planes*panel_plane):
                raise ValueError('invalid dense BF16 column sum geometry')
        elif pitch != w+2 or rows != n*(h+2)*pitch or (planes>1 and not plane):
            raise ValueError('invalid raster BF16 column sum geometry')
        if max(c, n if group else rows, pitch, h)>0xffffffff or self.source_bytes>0x7fffffffffffffff:
            raise ValueError('BF16 column sum geometry exceeds the stream ABI')

    @property
    def key(self): return f'float_loss_bias{self.bf16_column_sum}'

    @property
    def source_bytes(self):
        if self.compact:
            return self.compact.source_bytes
        n,c,_,_,_,rows,lanes,plane,group = self.geometry
        g,last = divmod(n-1,rows) if group else (0,rows-1)
        return 2*(g*group + ((c-1)//lanes)*plane + (last+1)*lanes)

    @property
    def destination_bytes(self): return ((self.geometry[1]+1)//2)*4

    @property
    def partials_bytes(self):
        compact=self.compact
        if compact:return compact.partials_bytes
        return 4*self.geometry[1] if not self.geometry[-1] else 4


def emit_bf16_column_sum(program,dma,dy,target,spec,complete,*,partials=None):
    if compact:=spec.compact:
        if partials is None:
            raise ValueError('compact column bias requires the ordered partials BO')
        from column_bias_ordered import emit_nchw_ordered
        return emit_nchw_ordered(program,dma,dy,target,partials,compact,complete)
    from column_bias_raster import emit_raster_bias
    return emit_raster_bias(program,dma,dy,target,partials,spec,complete)


def float_reduce_engine(fragments=('bf16','bf16_map','blocked','blocked_map','edge','float','map','norm','stats','relu')):
    return _engine('float_reduce', 'float_loss_kernel.cc', None, fragments)


def float_mean_engine():
    return _engine('float_mean', 'float_loss_kernel.cc', None)


def float_loss_engine(fragments=('frame',)):
    return _engine('float_loss', 'float_loss_kernel.cc', 'float_loss_frame_kernel',fragments)


def float_elementwise_engine():
    return _engine('float_elementwise', 'float_elementwise_kernel.cc', 'float_elementwise_frame_kernel')


def float_sigmoid_engine():
    # Same frame layouts and ABI as float_elementwise; the only engine
    # whose translation unit defines FLOAT_SIGMOID_VECTOR, so the vector
    # exp/log1p/divide code links only into images that run sigmoid or
    # log-sigmoid modes.
    return _engine('float_sigmoid', 'float_sigmoid_kernel.cc', 'float_sigmoid_frame',
                    vector_sigmoid=True)


def float_bn_engine():
    from float_bn import float_bn_engine as create
    return create()


def emit_float_div_out(program, dma, source, target, spec, complete):
    """Read one scalar per column and publish the exact quotient to public out=.

    The only arithmetic is one scalar quotient. A single row per shim
    creates its constant block once; the rest is a counted DMA drain.
    More rows would duplicate the quotient, not share the drain work.
    """
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from column_workers import split_range
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame, output_depth, start_dispatch

    name = 'float_elementwise'
    array = program.array
    blocks, tail = divmod(spec.div_out * 4, CORE_OUTPUT_BYTES)
    count = blocks + bool(tail)
    width = min(count, len(array.cores))
    ranges = split_range(count, width)
    program.select_engine(name, active=lambda c,r: c < width and r == 0)
    output_depth(array, 1, range(width))
    cs, ms = (getattr(program.placement,n).stage(name) for n in ('core','memory'))
    src_rings, src_specs = [], []
    for col in range(width):
        cb, mb = array.cores[col][0], array.memory[col]
        npu_write32(address=lock_value_address(col,1,0),value=1)
        npu_write32(address=lock_value_address(col,2,0),value=1)
        mi, ci = ms.frame('in').slot_offset(0), cs.frame('in').slot_offset(0)
        ml, cl = mb.locks, cb.locks
        src_rings.extend((
            dma.configure_ring(mb.tile,D.S2MM,4,[frame(mb.arena,4,mi,DmaLocks(ml[0],ml[1]))]),
            dma.configure_ring(mb.tile,D.MM2S,0,[frame(mb.arena,4,mi,DmaLocks(ml[1],ml[0]),packet=(0,PACKET_ROWS[0]))]),
            dma.configure_ring(cb.tile,D.S2MM,0,[frame(cb.arena,4,ci,DmaLocks(cl[0],cl[1]))]),
        ))
        src_specs.append((array.shims[col],D.MM2S,0,(frame(source,4),),0,True))
    start_dispatch(array, lambda c,r: (0,len(ranges[c]),spec.div_out) if c < width and r == 0 else (0,0,0))
    for ring in src_rings:
        dma.queue_ring(ring, 1)
    ingress = ResidentDmaWave(dma)
    ingress.launch(src_specs, range(width))
    ingress.finish()

    def drain(parts, size):
        rings = {}
        for col, _ in parts:
            cb, mb = array.cores[col][0], array.memory[col]
            co, mo = cs.frame('out').slot_offset(0), ms.frame('out').slot_offset(0)
            cl, ml = cb.locks, mb.locks
            rings[col] = (
                dma.configure_ring(cb.tile,D.MM2S,0,[frame(cb.arena,size,co,DmaLocks(cl[5],cl[4]))]),
                dma.configure_ring(mb.tile,D.S2MM,0,[frame(mb.arena,size,mo,DmaLocks(ml[2],ml[3]))]),
                dma.configure_ring(mb.tile,D.MM2S,1,[frame(mb.arena,size,mo,DmaLocks(ml[3],ml[2]))]),
            )
        resident = ResidentDmaWave(dma)
        for first in range(0,max(len(r) for _,r in parts),256):
            specs, done = [], []
            for col, r in parts:
                n = min(256,len(r)-first)
                if n <= 0:
                    continue
                for ring in rings[col]:
                    dma.queue_ring(ring,n)
                specs.append((array.shims[col],D.S2MM,0,
                    (frame(target,n*size,(r.start+first)*CORE_OUTPUT_BYTES),),0,True))
                done.append((col,first+n))
            resident.launch(specs,range(len(specs)))
            for col, n in done:
                for ring in rings[col]:
                    dma.ring_progress(ring,n)
        resident.finish()
        dma.free_synced([ring for group in rings.values() for ring in group])

    if blocks:
        drain([(col,range(r.start,min(r.stop,blocks))) for col,r in enumerate(ranges) if r.start<blocks],CORE_OUTPUT_BYTES)
    if tail:
        drain([(width-1,range(blocks,blocks+1))],tail)
    complete(src_rings)


def emit_float_loss(program, dma, source, target, spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame, output_depth, start_dispatch
    name = ('float_elementwise' if isinstance(spec, FloatElementwise) else
            'float_bn' if isinstance(spec, FloatBN) else 'float_loss')
    from column_workers import split_range
    array = program.array
    # Numerical frames are independent. The old broadcast computed the same
    # 1 KiB result four times; all consumers read only the first quarter of
    # each 4 KiB output slot. Supply a different frame to each row and DMA
    # each result into that original slot's first quarter.
    lanes = 1 if name == 'float_bn' else INPUT_PARTS
    full, tail = divmod(spec.tasks, lanes)
    groups = full + bool(tail)
    width = min(groups, 1 if name == 'float_bn' else len(array.cores))
    ranges = split_range(groups, width)
    full_passes = [(col, r.start * lanes, min(full, r.stop) - r.start, lanes)
                   for col, r in enumerate(ranges) if r.start < full]
    tail_passes = [(width - 1, full * lanes, 1, tail)] if tail else []

    def count_tasks(col, row):
        if col >= width or row >= lanes:
            return 0
        r = ranges[col]
        return len(r) - int(tail > 0 and col == width - 1 and row >= tail)

    program.select_engine(name, active=lambda c,r: count_tasks(c,r) > 0)
    output_depth(array, 1, range(width))
    for col in range(width):
        for row in range(lanes):
            npu_write32(address=lock_value_address(col, row + 2, 0), value=1)

    def worker_args(col, row):
        count = count_tasks(col, row)
        if name == 'float_loss':
            return loss_dispatch_words((count,))
        return (count, 0, 0, 0, 0) if name == 'float_bn' else (count, 0, 0)

    # All cores, even inactive ones, acknowledge dispatch through the done lock.
    start_dispatch(array, worker_args)
    cs, ms = program.placement.core.stage(name), program.placement.memory.stage(name)
    ci, mi = cs.frame('in'), ms.frame('in' if name == 'float_bn' else 'frame_ingress')
    co, mo = cs.frame('out'), ms.frame('out')

    def run_passes(passes):
        rings = {}
        for col, _, _, rows in passes:
            mb = array.memory[col]
            ml = mb.locks
            legs = rings[col] = []

            def ring(binding, direction, channel, frames):
                legs.append(dma.configure_ring(binding.tile, direction, channel, frames))

            # One stationary input slot: a refill waits for every active row.
            npu_write32(address=lock_value_address(col, 1, 0), value=rows)
            for row, binding in enumerate(array.cores[col][:rows]):
                ie, iff, _, _, oe, of_, _ = binding.locks
                ring(binding, D.S2MM, 0, [frame(binding.arena, INPUT_BYTES, ci.slot_offset(0), DmaLocks(ie, iff))])
                ring(binding, D.MM2S, 0, [frame(binding.arena, CORE_OUTPUT_BYTES, co.slot_offset(0), DmaLocks(of_, oe))])
                ring(mb, D.S2MM, row, [frame(mb.arena, CORE_OUTPUT_BYTES, mo.slot_offset(0) + row * CORE_OUTPUT_BYTES,
                                            DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))])
            ring(mb, D.S2MM, 4, [frame(mb.arena, rows * INPUT_BYTES, mi.slot_offset(0),
                                         DmaLocks(ml[0], ml[1], rows, rows))])
            ring(mb, D.MM2S, 0, [frame(mb.arena, INPUT_BYTES, mi.slot_offset(0) + row * INPUT_BYTES,
                                         DmaLocks(ml[1], ml[0]), packet=(0, PACKET_ROWS[row])) for row in range(rows)])
            ring(mb, D.MM2S, 1, [frame(mb.arena, CORE_OUTPUT_BYTES, mo.slot_offset(0) + row * CORE_OUTPUT_BYTES,
                                         DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row])) for row in range(rows)])
        resident = ResidentDmaWave(dma)
        # Keep the flattened shim BD repetition below 1024 and the core and
        # memory queues at one entry per wave even for uneven partitions.
        for first in range(0, max(p[2] for p in passes), 128):
            specs, terminal, progress = [], [], []
            for col, begin, passes_in_col, rows in passes:
                count = min(128, passes_in_col - first)
                if count <= 0:
                    continue
                at, frames = begin + first * rows, count * rows
                for leg in rings[col]:
                    dma.queue_ring(leg, count)
                shim = array.shims[col]
                specs.append((shim, D.MM2S, 0, (frame(source, frames * INPUT_BYTES, at * INPUT_BYTES),), 0, False))
                terminal.append(len(specs))
                result = frame(target, frames * CORE_OUTPUT_BYTES, at * OUTPUT_BYTES,
                               dims=((frames, OUTPUT_BYTES), (CORE_OUTPUT_BYTES, 1)))
                specs.append((shim, D.S2MM, 0, (result,), 0, True))
                progress.append((col, first + count))
            resident.launch(specs, terminal)
            for col, done in progress:
                for leg in rings[col]:
                    dma.ring_progress(leg, done)
        resident.finish()
        dma.free_synced([leg for column in rings.values() for leg in column])

    if full_passes:
        run_passes(full_passes)
    if tail_passes:
        run_passes(tail_passes)
