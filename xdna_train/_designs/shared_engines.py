"""Image adapters for existing engines, without replacing their arithmetic."""
from shared_program import ImageEngine, PreparedEngine


def window_engine(selection=None, *, program="base"):
    from window_program import program_keeps
    from window_stage import EnteredDispatch, PARAMETERS, SUMS, declare_window_stage, window_storage
    from conv3x3w import RTP_QCH

    words = RTP_QCH + 1
    if words != PARAMETERS - 1:
        raise ValueError("window parameters no longer leave the dispatch selector word")
    kept = program_keeps(program) if selection is None else selection.bodies
    # Statistics and the backward epilogue use the sum block. Plain selected
    # engines do not. Their separately keyed ABI need not reserve that 1 KiB.
    sums = SUMS[0] if selection is None or {"stats", "reduce", "epilogue"} & set(selection.fragments) else 4
    outputs = selection is not None and selection.output_mask != 0
    core, memory, persistent = window_storage(sum_elements=sums, outputs=outputs)

    def prepare():
        stage = declare_window_stage(kept, selection, sum_elements=sums)

        def bind(binding, placement, column, row, done):
            bound = stage.bind(binding, placement.core, column, row, done=done)
            return lambda: bound.emit(EnteredDispatch())

        # Streams program the export DMA on the part locks bind creates.
        resources = {} if stage.export_parts is None else {"export_parts": stage.export_parts}
        return PreparedEngine(tuple(stage.kernels.values()), bind, resources)

    return ImageEngine("window", selection.identity if selection is not None else program,
                       core, memory, persistent, words, 1, prepare)


def dw_engine():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    import weight_update as wu
    from arena_port import ArenaPort, frame_view
    from dw_engine import declare_dw_kernels, emit_dw
    from aie.dialects.aiex import v8bfp16ebs8

    def prepare():
        kernels = declare_dw_kernels(Path(__file__).with_name("conv3x3w_dw_kernel.cc"), {
            "x": np.ndarray[(wu.WIN, wu.K_STEP), np.dtype[bfloat16]],
            "dy": np.ndarray[(wu.STEP, wu.CO_ROW), np.dtype[bfloat16]],
            "acc": np.ndarray[(wu.ACC,), np.dtype[np.float32]],
            "scratch": np.ndarray[(4 * wu.STEP,), np.dtype[v8bfp16ebs8]]}, wu.dw_layout.default_aie_kernels(), wu.WIN)
        for kernel in kernels.values():
            kernel.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage("dw")
            ie, iff, de, df, oe, of, ready = binding.locks
            xp = ArenaPort(binding.arena, layout.frame("in"), iff, ie, binding.cursors, 0)
            yp = ArenaPort(binding.arena, layout.frame("second"), df, de, binding.cursors, 1)
            cp = ArenaPort(binding.arena, layout.frame("out"), oe, of, binding.cursors, 2)

            def emit():
                if column < wu.DW_COLS:
                    scratch = frame_view(binding.arena, layout.frame("scratch"))
                    xp.reset(); yp.reset(); cp.reset()
                    emit_dw(xp, yp, cp, kernels["zero_dw_f32"], kernels["dw_window"], scratch, binding.parameters[1])
            return emit

        return PreparedEngine(tuple(kernels.values()), bind)

    return ImageEngine("dw", "dw", _storage(wu.CORE_PLAN, "dw", wu.CORE_PLAN.stack_bytes),
                       _storage(wu.MEMORY_PLAN, "dw", 0), 64, 6, 2, prepare)


def optimizer_engine():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    import weight_update as wu
    from adam_engine import declare_adam_kernels, emit_adam, emit_pack
    from arena_port import ArenaPort, frame_view

    def prepare():
        kernels = declare_adam_kernels(Path(__file__).with_name("adam_kernel.cc"), {
            "state": np.ndarray[(wu.IN_OBJ,), np.dtype[bfloat16]],
            "output": np.ndarray[(wu.OUT_OBJ,), np.dtype[bfloat16]],
            "params": np.ndarray[(wu.PRM,), np.dtype[np.float32]], "i32": np.int32}, wu.adam_layout.default_aie_kernels())
        for kernel in kernels.values():
            kernel.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage("state")
            ie, iff, de, df, oe, of, ready = binding.locks
            sp = ArenaPort(binding.arena, layout.frame("in"), iff, ie, binding.cursors, 0)
            op = ArenaPort(binding.arena, layout.frame("out"), oe, of, binding.cursors, 2)

            def emit():
                params = frame_view(binding.arena, layout.frame("params"))
                sp.reset(); op.reset()
                emit_adam(sp, op, kernels["adam_chunk"], kernels["adam_params"], params, binding.parameters[3])
                sp.reset(); op.reset()
                emit_pack(sp, op, kernels["pack_half"], binding.parameters[4], binding.parameters[5])
            return emit

        return PreparedEngine(tuple(kernels.values()), bind)

    return ImageEngine("state", "adam+pack", _storage(wu.CORE_PLAN, "state", wu.CORE_PLAN.stack_bytes),
                       _storage(wu.MEMORY_PLAN, "state", 0), 64, 6, 2, prepare)


def _storage(plan, name, stack):
    from stage_storage import StageStorage
    return StageStorage(name, tuple(p.frame for p in plan.stage(name).frames), stack)
