"""Image adapters for existing engines, without replacing their arithmetic."""
from shared_program import ImageEngine, PreparedEngine
from spatial_window import spatial_window_engine, spatial_window_bias_engine
from grouped_spatial import depthwise_window_engine, depthwise_dw_engine, grouped_window_engine, grouped_dw_engine
from spatial_dw import spatial_dw_engine
from dilated_dw import dilated_dw_engine


def window_engine(selection=None, *, program="base"):
    from window_program import program_keeps
    from window_stage import EnteredDispatch, PARAMETERS, SUMS, declare_window_stage, window_storage

    # Every window RTP word, including BLOCK_GROUPS, belongs to the engine.
    # Shared dispatch appends its selector after that private prefix.
    words = PARAMETERS
    parameter_count = words + 1
    kept = program_keeps(program) if selection is None else selection.bodies
    # Statistics and the backward epilogue use the sum block. Plain selected
    # engines do not. Their separately keyed ABI need not reserve that 1 KiB.
    sums = SUMS[0] if selection is None or {"stats", "reduce", "epilogue", "bn_bias"} & set(selection.fragments) else 4
    outputs = selection is not None and selection.output_mask != 0
    sum_ingress = selection is not None and 'sum' in selection.engines
    epi_ingress = selection is not None and 'epilogue' in selection.fragments
    sigmoid_ingress = selection is not None and 'sigmoid_backward' in selection.fragments
    core, memory, persistent = window_storage(sum_elements=sums, outputs=outputs, sum_ingress=sum_ingress,
                                              epi_ingress=epi_ingress, sigmoid_ingress=sigmoid_ingress,
                                              parameter_count=parameter_count)
    folded = selection is not None and 'fold_worker' in selection.engines
    sampled = selection is not None and 'sample_stream' in selection.engines
    if sampled:
        from dense_sample_stream import bind_sample, declare_sample_kernel, dispatch_sample_mode
    if folded:
        from dense_sample_fold import bind_fold, declare_fold_kernel, dispatch_fold_mode, reserve_fold_storage, SLOT_BYTES
        core, memory = reserve_fold_storage(core, memory)

    def prepare():
        stage = declare_window_stage(kept, selection, sum_elements=sums, parameter_count=parameter_count)
        fold_kernel = None
        sample_kernel = declare_sample_kernel() if sampled else None
        if sample_kernel is not None:
            sample_kernel.resolve()
        if folded:
            import numpy as np
            from ml_dtypes import bfloat16
            slot_type = np.ndarray[(SLOT_BYTES // 2,), np.dtype[bfloat16]]
            fold_kernel = declare_fold_kernel(slot_type, slot_type)
            fold_kernel.resolve()

        def bind(binding, placement, column, row, done):
            bound = stage.bind(binding, placement.core, column, row, done=done)
            ordinary = lambda: bound.emit(EnteredDispatch())
            if folded:
                worker = bind_fold(binding, fold_kernel) if (column, row) == (0, 0) else lambda: None
                if set(selection.engines) <= {'fold_worker', 'copy'}:
                    return worker
                ordinary = lambda ordinary=ordinary: dispatch_fold_mode(binding.parameters[0], worker, ordinary)
            if sampled:
                # Row 0 of every column runs sample waves (dense_sample_stream).
                sample = bind_sample(binding, placement, sample_kernel) if row == 0 else lambda: None
                if set(selection.engines) <= {'sample_stream', 'copy'}:
                    return sample
                return lambda: dispatch_sample_mode(binding.parameters[0], sample, ordinary)
            return ordinary

        # Streams program the export DMA on the part locks bind creates.
        resources = {} if stage.export_parts is None else {"export_parts": stage.export_parts}
        extras = tuple(k for k in (fold_kernel, sample_kernel) if k is not None)
        return PreparedEngine(tuple(stage.kernels.values()) + extras, bind, resources)

    return ImageEngine("window", selection.identity if selection is not None else program,
                       core, memory, persistent, words, 1, prepare)


def dw_engine():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    import weight_update as wu
    from arena_port import ArenaPort, frame_view
    from dw_engine import declare_dw_kernels, emit_dw
    from dw_flat_output import MAP_STEP
    from dw_logical_project import declare_dense_project
    from dataclasses import replace
    from aie.dialects.aiex import v8bfp16ebs8
    from aie.iron.controlflow import range_

    def prepare():
        kernels = declare_dw_kernels(Path(__file__).with_name("conv3x3w_dw_kernel.cc"), {
            "x": np.ndarray[(wu.WIN, wu.K_STEP), np.dtype[bfloat16]],
            "dy": np.ndarray[(wu.STEP, wu.CO_ROW), np.dtype[bfloat16]],
            "acc": np.ndarray[(wu.ACC,), np.dtype[np.float32]],
            "sum": np.ndarray[(wu.CO_ROW,), np.dtype[np.float32]],
            "map_x": np.ndarray[(MAP_STEP, wu.K_STEP), np.dtype[bfloat16]],
            "map_dy": np.ndarray[(MAP_STEP, wu.CO_ROW), np.dtype[bfloat16]],
            "scratch": np.ndarray[(4 * wu.STEP,), np.dtype[v8bfp16ebs8]]}, wu.dw_layout.default_aie_kernels(), wu.WIN,
            mapped=True)
        kernels.update(declare_dense_project())
        for kernel in kernels.values():
            kernel.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage("dw")
            ie, iff, de, df, oe, of, ready = binding.locks
            xp = ArenaPort(binding.arena, layout.frame("in"), iff, ie, binding.cursors, 0)
            yp = ArenaPort(binding.arena, layout.frame("second"), df, de, binding.cursors, 1)
            cp = ArenaPort(binding.arena, layout.frame("out"), oe, of, binding.cursors, 2)
            mapped = wu.map_layout(layout)
            def emit():
                from aie.dialects import arith,scf
                from aie.extras.dialects.arith import constant
                from aie.ir import InsertionPoint,IntegerType
                from dw_logical_project import PROJECTION_RUN

                i32 = IntegerType.get_signless(32)
                zero = constant(0,i32)
                params=binding.parameters
                projection_run=arith.cmpi(arith.CmpIPredicate.eq,params[5],constant(PROJECTION_RUN,i32))
                if column < wu.DW_COLS:
                    scratch = frame_view(binding.arena, layout.frame("scratch"))
                    for _ in range_(arith.select(projection_run,zero,params[0])):
                        xp.reset(); yp.reset(); cp.reset()
                        conv_bias = None
                        if column == 0:
                            conv_bias = (kernels['dw_zero_conv_bias'], kernels['dw_add_conv_bias'],
                                         kernels['dw_emit_conv_bias'], frame_view(binding.arena, layout.frame('bias_sum')),
                                         binding.parameters[4])
                        emit_dw(xp, yp, cp, kernels["zero_dw_f32"], kernels["dw_window"], scratch,
                                binding.parameters[1], conv_bias=conv_bias)
                    from dw_flat_output import MAP_GROUP, MAP_STEP
                    short = arith.cmpi(arith.CmpIPredicate.slt,params[3],constant(MAP_GROUP//MAP_STEP,i32))
                    depth = arith.select(short,constant(1,i32),constant(2,i32))
                    mx = ArenaPort(binding.arena, mapped.frame('in'), iff, ie, binding.cursors, 0, depth=depth)
                    my = ArenaPort(binding.arena, mapped.frame('second'), df, de, binding.cursors, 1, depth=depth)
                    mx.reset(); my.reset(); cp.reset()
                    for _ in range_(arith.select(projection_run,zero,params[2])):
                        emit_dw(mx, my, cp, kernels["zero_dw_f32"], kernels["dw_map_window"], scratch,
                                binding.parameters[3], narrow=kernels["dw_narrow_map"],
                                bias=(kernels["dw_add_map_bias"], kernels["dw_narrow_map_bias"], binding.parameters[4]))
                phase=scf.IfOp(projection_run)
                with InsertionPoint(phase.then_block):
                    source = ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0,depth=1)
                    source.reset(); cp.reset()
                    def compact(width):
                        x=source.acquire(1); out=cp.acquire(1)
                        kernels['dw_project_compact_slab'](x,out,width)
                        source.release(1); cp.release(1)

                    tail=arith.cmpi(arith.CmpIPredicate.ne,params[3],zero)
                    for _ in range_(params[0]):
                        for _ in range_(params[1]):
                            x=source.acquire(1); out=cp.acquire(1)
                            kernels['dw_project_dense_slab'](x,out)
                            source.release(1); cp.release(1)
                        for _ in range_(params[2]): compact(params[4])
                        for _ in range_(arith.select(tail,constant(1,i32),zero)):
                            compact(params[3])
                    scf.yield_([])
            return emit

        return PreparedEngine(tuple(kernels.values()), bind)

    return ImageEngine("dw", "dw", _storage(wu.CORE_PLAN, "dw", wu.CORE_PLAN.stack_bytes),
                       _storage(wu.MEMORY_PLAN, "dw", 0), 64, 6, 2, prepare)


def dense_optimizer_engine():
    from dense_adam_fused import dense_optimizer_engine as make_engine
    return make_engine()


def conv_optimizer_engine():
    from dense_adam_fused import dense_optimizer_engine
    return dense_optimizer_engine(native_conv=True)


def conv4_optimizer_engine():
    from conv4_adam_fused import engine
    return engine()


def optimizer_engine():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    import weight_update as wu
    from adam_engine import declare_adam_kernels, emit_shared_adam, emit_pack
    from arena_port import ArenaPort, frame_view
    from dense_state_ingress import IN_BYTES, OUT_BYTES, bind_worker, declare_kernel

    def prepare():
        kernels = declare_adam_kernels(Path(__file__).with_name("adam_kernel.cc"), {
            "state": np.ndarray[(wu.IN_OBJ,), np.dtype[bfloat16]],
            "output": np.ndarray[(wu.OUT_OBJ,), np.dtype[bfloat16]],
            "params": np.ndarray[(wu.PRM,), np.dtype[np.float32]], "i32": np.int32}, wu.adam_layout.default_aie_kernels())
        for kernel in kernels.values():
            kernel.resolve()
        ingress = declare_kernel()
        ingress.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage("state")
            if min(layout.arena_bytes, placement.memory.stage("state").arena_bytes) < IN_BYTES + OUT_BYTES:
                raise ValueError('dense ingress does not fit the shared state arena')
            ie, iff, de, df, oe, of, ready = binding.locks
            sp = ArenaPort(binding.arena, layout.frame("in"), iff, ie, binding.cursors, 0)
            op = ArenaPort(binding.arena, layout.frame("out"), oe, of, binding.cursors, 2)

            def emit():
                params = frame_view(binding.arena, layout.frame("params"))
                sp.reset(); op.reset()
                emit_shared_adam(sp, op, kernels["adam_chunk"], kernels["adam_params"], params,
                                 binding.parameters[3], binding.parameters[2])
                sp.reset(); op.reset()
                emit_pack(sp, op, kernels["pack_half"], binding.parameters[4], binding.parameters[5],
                          forward_mode=binding.parameters[0])
            return bind_worker(binding, ingress, emit)

        return PreparedEngine((*kernels.values(), ingress), bind)

    return ImageEngine("state", "adam+pack", _storage(wu.CORE_PLAN, "state", wu.CORE_PLAN.stack_bytes),
                       _storage(wu.MEMORY_PLAN, "state", 0), 64, 6, 2, prepare)


def parameter_pack_engine(fragments=('pack',)):
    from dataclasses import replace
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    import weight_update as wu
    from aie.iron.controlflow import range_
    from arena_port import ArenaPort
    from kernel_declarations import KernelSpec, declare_kernels

    def prepare():
        specs = []
        if 'pack' in fragments:
            specs.append(KernelSpec('pack_flat', ('state', 'output'), ('-Oz', '-I{include}')))
        if 'bias' in fragments:
            specs.append(KernelSpec('pack_bias_half', ('state', 'output', 'i32', 'i32'), ('-Oz', '-I{include}')))
        flags = tuple('-DXDNA_PARAMETER_' + f.upper() for f in fragments)
        kernels = declare_kernels(Path(__file__).with_name('pack_flat_kernel.cc'), {
            'state': np.ndarray[(wu.IN_OBJ,), np.dtype[bfloat16]],
            'output': np.ndarray[(wu.OUT_OBJ,), np.dtype[bfloat16]],
            'i32': np.int32,
        }, {'include': wu.adam_layout.default_aie_kernels()},
            specs, extra_flags={spec.symbol: flags for spec in specs})
        for kernel in kernels.values(): kernel.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage('parameter_pack')
            ie, iff, de, df, oe, of, ready = binding.locks
            source = ArenaPort(binding.arena, layout.frame('in'), iff, ie, binding.cursors, 0)
            target = ArenaPort(binding.arena, layout.frame('out'), oe, of, binding.cursors, 2)

            def emit():
                source.reset(); target.reset()
                from aie.dialects import arith, scf
                from aie.extras.dialects.arith import constant
                from aie.ir import InsertionPoint, IntegerType
                i32=IntegerType.get_signless(32)
                def k(n): return constant(n,i32)
                p=binding.parameters[0]
                def bias_packet():
                    from aie.dialects.aie import LockAction,use_lock
                    from arena_port import frame_view
                    inp=frame_view(binding.arena,layout.frame('in'))
                    out=frame_view(binding.arena,layout.frame('out'))
                    blocks=arith.andi(p,k(1023))
                    objects=arith.addi(arith.andi(arith.shrui(p,k(10)),k(15)),k(1))
                    slot=arith.andi(arith.shrui(p,k(14)),k(15))
                    tail=arith.addi(arith.andi(arith.shrui(p,k(18)),k(127)),k(1))
                    for b in range_(blocks):
                        last=arith.cmpi(arith.CmpIPredicate.eq,arith.index_cast(i32,b),arith.subi(blocks,k(1)))
                        valid=arith.select(last,tail,k(128))
                        source.wait()
                        for obj in range_(objects):
                            active=arith.cmpi(arith.CmpIPredicate.eq,arith.index_cast(i32,obj),slot)
                            for half in (0,64):
                                target.wait()
                                kernels['pack_bias_half'](inp,out,k(half),arith.select(active,valid,k(0)))
                                use_lock(of,LockAction.Release,value=1)
                        use_lock(ie,LockAction.Release,value=1)
                def pack():
                    for _ in range_(p):
                        inp = source.acquire(1)
                        out = target.acquire(1)
                        kernels['pack_flat'](inp, out)
                        source.release(1)
                        target.release(1)
                if 'pack' not in fragments:
                    bias_packet()
                elif 'bias' not in fragments:
                    pack()
                else:
                    dispatch=scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt,p,k(0)),has_else=True)
                    with InsertionPoint(dispatch.then_block):
                        bias_packet(); scf.yield_([])
                    with InsertionPoint(dispatch.else_block):
                        pack(); scf.yield_([])
            return emit

        return PreparedEngine(tuple(kernels.values()), bind)

    return ImageEngine('parameter_pack', 'nchw-bf16-v2+'+'+'.join(fragments),
        replace(_storage(wu.CORE_PLAN, 'state', wu.CORE_PLAN.stack_bytes), name='parameter_pack'),
        replace(_storage(wu.MEMORY_PLAN, 'state', 0), name='parameter_pack'), 64, 1, 2, prepare)


def halfword_copy_engine():
    from halfword_copy import halfword_copy_engine as create
    return create()


def copy_engine():
    from copy_engine import copy_engine as create
    return create()


def compact_phase_split_engine():
    from compact_phase_split import compact_phase_split_engine as create
    return create()


def max_pool_stripe_engine():
    from max_pool_stripe import max_pool_stripe_engine as create
    return create()


def adaptive_sweep_engine():
    from adaptive_pool import adaptive_sweep_engine as create
    return create()


def adaptive_pool_engine():
    from adaptive_pool import adaptive_pool_engine as create
    return create()


def float_mean_engine():
    from float_loss import float_mean_engine as create
    return create()


def float_reduce_engine(fragments=('bf16','bf16_map','blocked','blocked_map','edge','float','map','norm','stats','relu')):
    from float_loss import float_reduce_engine as create
    return create(fragments)


def float_loss_engine(fragments=('frame',)):
    from float_loss import float_loss_engine as create
    return create(fragments)


def float_elementwise_engine():
    from float_loss import float_elementwise_engine as create
    return create()


def float_sigmoid_engine():
    from float_loss import float_sigmoid_engine as create
    return create()


def float_bn_engine():
    from float_loss import float_bn_engine as create
    return create()


def float_ce_log_engine(fragments=('rows','sweeps')):
    from float_ce import float_ce_log_engine as create
    return create(fragments)

def float_ce_nll_engine(fragments=('fitted','indexed')):
    from float_ce import float_ce_nll_engine as create
    return create(fragments)

def float_ce_engine():
    from float_ce import float_ce_engine as create
    return create()


def _storage(plan, name, stack):
    from stage_storage import StageStorage
    return StageStorage(name, tuple(p.frame for p in plan.stage(name).frames), stack)
