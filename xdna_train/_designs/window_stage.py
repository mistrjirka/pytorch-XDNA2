"""Window engine bindings for a shared program's array and dispatch loop.

The caller owns the array, core loop and stage barrier. These bindings reuse
window_worker and its kernels without owning a program or a runtime sequence.
"""
from dataclasses import dataclass
import numpy as np
from ml_dtypes import bfloat16
import conv3x3w as cw
from arena_port import ArenaPort, frame_view
from stage_storage import FrameStorage, StageStorage, StorageType as T, align_up, require_integer
from window_kernels import declare_window_kernels
from window_worker import WORKER_KERNELS, create_window_worker, emit_spatial_windows
from window_sigmoid_replay import SIGMOID_B_OBJECTS
from aie.dialects.aie import LockAction, buffer, lock, use_lock
from aie.dialects.aiex import v8bfp16ebs8


K, WIN, PARAMETERS = cw.K_STEP, cw.WIN_ROWS, cw.RTP_LEN
WINDOW_ELEMENTS = cw.ROWS * WIN * K              # one memory-tile window frame (a column's 4 windows)
OBJECT_RECORDS = K * cw.N // 8                   # one B object
TILE_ELEMENTS = cw.ROWS * cw.M_CORE * cw.N       # one gathered output frame (a column's 4 tiles)
OBJ = OBJECT_RECORDS * 9
WINDOW = WIN * K * 2
TILE = cw.M_CORE * cw.N * 2
# The core reorders its tile into the compatibility stream order by
# iteration: 16 runs of one 512-element block (rows of the block before its
# 8-channel column blocks). Its free lock counts these parts.
PARTS = TILE // 1024
# Persistent per core: cursors (32 B), parameters, then the fragments' state
# (AIE2P aligned buffers start on 32 bytes).
# state: prologue/phase counters, then the output geometry max_mask reads
# (8 words fill the 32-byte slot before geo).
STATE, GEO, SUMS = (8,), (4,), (4 + 256,)
STATE_AT = 32 + 4 * PARAMETERS
GEO_AT, SUMS_AT = STATE_AT + 32, STATE_AT + 64
PERSISTENT = SUMS_AT + 4 * SUMS[0]
# Tagged exports: four control words after the sums, one 512-value part slot,
# and two core locks the stream resets per dispatch (window_output.py).
CONTROL = (5,)
EXPORT_PART = 512
PART_FREE_LOCK, PART_FULL_LOCK = 8, 9


def parameter_padding(parameter_count):
    # Shared programs append their dispatch selector to the private RTPs.
    # Move the following buffers past the expanded RTP array, still aligned.
    return align_up(32 + 4 * parameter_count, 32) - STATE_AT


def control_at(sum_elements, parameter_count=PARAMETERS):
    return align_up(SUMS_AT + 4 * sum_elements, 32) + parameter_padding(parameter_count)


# Two 3x3 K chunks, up to two prologue objects and one epilogue object.
EPI_B_OBJECTS = 21


def window_storage(*, sum_elements=SUMS[0], outputs=False, sum_ingress=False, epi_ingress=False,
                   sigmoid_ingress=False, parameter_count=PARAMETERS, tile_rows=cw.M_CORE,
                   window_rows=WIN, stage_name='window'):
    require_integer(sum_elements, "window sum elements", minimum=4)
    frames = (
        FrameStorage("in", (window_rows, K), T.BF16, 1),
        FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
        FrameStorage("out", (tile_rows, cw.N), T.BF16, 1))
    if outputs:
        frames += (FrameStorage("export_part", (EXPORT_PART,), T.BF16, 1),)
    core = StageStorage(stage_name, frames, 0xA00)
    memory_frames = (
        FrameStorage("in", (cw.ROWS * window_rows, K), T.BF16, 1),
        FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
        FrameStorage("out", (cw.ROWS*tile_rows*cw.N,), T.BF16, 1))
    if sum_ingress or epi_ingress:
        # The two uses of input 5 are stage-exclusive.
        memory_frames += (FrameStorage('sum_in' if sum_ingress else 'epi_xe', (cw.ROWS*window_rows, K), T.BF16, 1),)
    if epi_ingress:
        # K3 borrows the beginning of the resident-B range for the wider X
        # slab; the rest is split between its alternating B receives.
        memory_frames = (memory_frames[0], FrameStorage('epi_b', (EPI_B_OBJECTS*K, cw.N//8), T.BFP8, 1),
                         *memory_frames[1:])
    if sigmoid_ingress:
        memory_frames += (FrameStorage('sigmoid_b', (SIGMOID_B_OBJECTS*K, cw.N//8), T.BFP8),)
    memory = StageStorage(stage_name, memory_frames, 0)
    memory_bytes = sum(f.stride * f.depth for f in memory_frames)
    if memory_bytes > 512 * 1024:
        raise ValueError(f'standalone window memory tile needs {memory_bytes} bytes (limit 524288)')
    # Compatibility keeps the full sum block to preserve its stream ABI.
    # A separately keyed program may shrink it when no reduction uses it.
    if outputs:
        return core, memory, control_at(sum_elements, parameter_count) + 4 * CONTROL[0]
    return core, memory, SUMS_AT + 4 * sum_elements + parameter_padding(parameter_count)


class WindowPort(ArenaPort):
    """A depth-one window has a fixed address, not a dynamic slot cursor."""

    def reset(self):
        pass

    def acquire(self, count):
        if count != 1 or self.placement.frame.depth != 1:
            raise ValueError("the window port needs one fixed slot")
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=1)
        return frame_view(self.arena, self.placement, 0)

    def release(self, count):
        if count != 1:
            raise ValueError("the window port releases one slot")
        use_lock(self.release_lock, LockAction.Release, value=1)


class TilePort(ArenaPort):
    """An output tile whose DMA drains it in 1024-byte runs."""

    def acquire(self, count):
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=self.placement.frame.frame_bytes//1024)
        return frame_view(self.arena, self.placement, 0)

    def release(self, count):
        use_lock(self.release_lock, LockAction.Release, value=self.placement.frame.frame_bytes//1024)


class DispatchGate:
    """The worker's dispatch barrier on the profile's ready lock.

    The controller writes the stage parameters, then sets the ready lock to 1; the
    core takes it before reading them. Every DMA chain starts at slot 0, so
    the cursors reset with it. The worker may still read parameters after
    its last output tile (BDROP), as on the compatibility FIFOs.
    """

    def __init__(self, ready, ports):
        self.ready, self.ports = ready, ports

    def wait_for_value(self, value):
        use_lock(self.ready, LockAction.AcquireGreaterEqual, value=value)
        for port in self.ports:
            port.reset()

    def release_with_value(self, value):
        pass


class EnteredDispatch:
    def wait_for_value(self, value):
        pass

    def release_with_value(self, value):
        pass


class ResetInputs:
    def __init__(self, barrier, ports):
        self.barrier, self.ports = barrier, ports

    def wait_for_value(self, value):
        self.barrier.wait_for_value(value)
        for port in self.ports:
            port.reset()

    def release_with_value(self, value):
        self.barrier.release_with_value(value)


@dataclass(frozen=True)
class BoundWindowCore:
    binding: object
    layout: object
    kernels: dict
    worker: object
    state: object
    geo: object
    sums: object
    done: object
    outputs: object = None
    dense_only: bool = False

    def emit(self, barrier=None):
        ie, iff, de, df, oe, of, ready = self.binding.locks
        xp = WindowPort(self.binding.arena, self.layout.frame("in"), iff, ie, self.binding.cursors, 0)
        bp = ArenaPort(self.binding.arena, self.layout.frame("second"), df, de, self.binding.cursors, 1)
        cp = TilePort(self.binding.arena, self.layout.frame("out"), oe, of, self.binding.cursors, 2)
        gate = DispatchGate(ready, (xp, bp)) if barrier is None else ResetInputs(barrier, (xp, bp))
        def ordinary(dispatch):
            arguments = (xp, bp, cp, *[self.kernels.get(symbol) for symbol in WORKER_KERNELS],
                         self.binding.parameters, self.state, self.sums, self.geo, dispatch)
            if self.outputs is None:
                self.worker(*arguments)
            else:
                self.worker(*arguments, outputs=self._outputs(oe))

        if 'spatial_window_mac' in self.kernels or 'spatial_window_bias_mac' in self.kernels:
            gate.wait_for_value(1)
            emit_spatial_windows(xp, bp, cp, self.kernels, self.binding.parameters)
            return
        if 'dense_window_mac' not in self.kernels:
            ordinary(gate)
            return

        from dense_window_worker import dispatch_window_mode, emit_dense_window
        gate.wait_for_value(1)
        gate.release_with_value(1)

        def dense():
            # Unlike the ordinary tile, a dense C slab has one lock token;
            # the DMA returns it only after draining all its narrowed values.
            out = WindowPort(self.binding.arena, self.layout.frame('out'), oe, of, self.binding.cursors, 2)
            fixed_a = frame_view(self.binding.arena, self.layout.frame('in'), 0)
            emit_dense_window(xp, bp, out, fixed_a, self.kernels, self.binding.parameters)

        if self.dense_only:
            dense()
        else:
            dispatch_window_mode(self.binding.parameters, dense, lambda: ordinary(EnteredDispatch()))

    def _outputs(self, raw_free):
        from window_output import OutputAttachment

        free, full, control = self.outputs
        parts = WindowPort(self.binding.arena, self.layout.frame("export_part"), free, full, self.binding.cursors, 0)

        def recycle_tile(count):
            # Exports drained the tile through the part slot. Return the raw
            # tile to the producer without signalling its DMA.
            if count != 1:
                raise ValueError("an export recycles one producer tile")
            use_lock(raw_free, LockAction.Release, value=PARTS)

        return OutputAttachment(parts, self.kernels["window_output_control"], self.kernels["unary_export_part"],
                                control, recycle_tile, self.kernels.get("unary_export_saved_input"))


@dataclass(frozen=True)
class WindowStage:
    kernels: dict
    worker: object
    sum_elements: int = SUMS[0]
    # (column, row) -> (part free, part full) locks for the stream's export DMA.
    export_parts: dict | None = None
    dense_only: bool = False
    parameter_count: int = PARAMETERS

    def bind(self, binding, core_plan, column, row, *, done=None):
        base = core_plan.stack_bytes
        def persistent(shape, at, name):
            return buffer(binding.tile, np.ndarray[shape, np.dtype[np.int32]], name=f"{name}_{column}_{row}",
                          initial_value=np.zeros(shape, np.int32), address=base + at)
        padding = parameter_padding(self.parameter_count)
        state = persistent(STATE, STATE_AT + padding, "state")
        geo = persistent(GEO, GEO_AT + padding, "geo")
        sums = persistent((self.sum_elements,), SUMS_AT + padding, "sums")

        if done is None:
            done = lock(binding.tile, lock_id=7, init=0)
        layout = core_plan.stage("window")
        outputs = None
        if self.export_parts is not None:
            if "export_part" not in {frame.frame.name for frame in layout.frames}:
                raise ValueError("this window program has no export part frame")
            free = lock(binding.tile, lock_id=PART_FREE_LOCK, init=1)
            full = lock(binding.tile, lock_id=PART_FULL_LOCK, init=0)
            control = buffer(binding.tile, np.ndarray[CONTROL, np.dtype[np.int32]], name=f"output_control_{column}_{row}",
                             initial_value=np.zeros(CONTROL, np.int32),
                             address=base + control_at(self.sum_elements, self.parameter_count))
            self.export_parts[column, row] = (free, full)
            outputs = (free, full, control)
        return BoundWindowCore(binding, layout, self.kernels, self.worker, state, geo, sums, done, outputs, self.dense_only)


def declare_window_stage(kept, selection, *, sum_elements=SUMS[0], parameter_count=PARAMETERS):
    require_integer(sum_elements, "window sum elements", minimum=4)
    if sum_elements < SUMS[0] and (selection is None or {"stats", "reduce", "epilogue"} & set(selection.fragments)):
        raise ValueError("window reductions need the complete sum block")
    types = {"a": np.ndarray[(WIN, K), np.dtype[bfloat16]], "b": np.ndarray[(K, cw.N // 8), np.dtype[v8bfp16ebs8]],
             "c": np.ndarray[(cw.M_CORE, cw.N), np.dtype[bfloat16]],
             "rtp": np.ndarray[(parameter_count,), np.dtype[np.int32]], "state": np.ndarray[STATE, np.dtype[np.int32]],
             "est": np.ndarray[(sum_elements,), np.dtype[np.int32]], "geo": np.ndarray[GEO, np.dtype[np.int32]],
             "part": np.ndarray[(EXPORT_PART,), np.dtype[bfloat16]],
             "control": np.ndarray[CONTROL, np.dtype[np.int32]], "i32": np.int32}
    kernels = declare_window_kernels(
        cw.KERNEL_SRC, types,
        {"DIM_M": cw.M_CORE, "DIM_K": K, "DIM_N": cw.NH, "include": cw.default_aie_kernels(), "WIN_R": WIN,
         "GROUP_OUT": cw.GROUP_OUT_ROWS, "RTP_CORE": cw.RTP_CORE, "RTP_PSTEP": cw.RTP_PSTEP,
         "RTP_PWIN": cw.RTP_PWIN, "RTP_SEG": cw.RTP_SEG, "RTP_EPID": cw.RTP_EPID, "RTP_NPASS": cw.RTP_NPASS,
         "RTP_PU": cw.RTP_PU, "RTP_PNW": cw.RTP_PNW, "RTP_PIT": cw.RTP_PIT, "RTP_QCH": cw.RTP_QCH,
         "RTP_BLOCK_GROUPS": cw.RTP_BLOCK_GROUPS,
         "RTP_MINNER": cw.RTP_MINNER, "RTP_MSRC": cw.RTP_MSRC, "RTP_MODE": cw.RTP_MODE, "RTP_MATR": cw.RTP_MATR,
         "RTP_COMB": cw.RTP_COMB},
        kept, selection)
    mask = 0 if selection is None else selection.output_mask
    if mask:
        from kernel_declarations import declare_kernels
        from unary_fragments import KERNEL_SOURCE, export_kernel_specs
        from window_output import CONTROL_SOURCE, control_kernel_specs

        kernels.update(declare_kernels(KERNEL_SOURCE, types, {}, export_kernel_specs(
            mask, core_word=cw.RTP_CORE, window_rows=WIN, compact_word=cw.RTP_PCH)))
        kernels.update(declare_kernels(CONTROL_SOURCE, types, {}, control_kernel_specs()))
    for kernel in kernels.values():
        kernel.resolve()
    core_fn = create_window_worker({
        "EPI": cw.RTP_EPI, "MAT": cw.RTP_MAT, "MAT2": cw.RTP_MAT2, "MATR": cw.RTP_MATR,
        "STAT": cw.RTP_STAT, "COEFB": cw.RTP_COEFB, "COEF": cw.RTP_COEF, "COUNTS": cw.RTP_COUNTS,
        "NPRO": cw.RTP_NPRO, "NTAPS": cw.RTP_NTAPS, "TBASE": cw.RTP_TBASE, "NPASS": cw.RTP_NPASS,
        "MODE": cw.RTP_MODE, "EPID": cw.RTP_EPID, "MSRC": cw.RTP_MSRC, "PRO": cw.RTP_PRO,
        "MINNER": cw.RTP_MINNER, "BDROP": cw.RTP_BDROP, "PCH": cw.RTP_PCH, "PIT": cw.RTP_PIT,
        "PNW": cw.RTP_PNW, "COMB": cw.RTP_COMB, "CARRY": cw.RTP_PU, "PHASES": cw.RTP_QCH,
        "BLOCK": cw.RTP_BLOCK_GROUPS,
    }, WIN, len(cw.TAPS), selection)
    return WindowStage(kernels, core_fn, sum_elements, {} if mask else None,
                       dense_only=selection is not None and selection.engines == ('dense',),
                       parameter_count=parameter_count)
