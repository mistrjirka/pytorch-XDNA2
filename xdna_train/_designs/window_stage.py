"""Window engine bindings for a shared program's array and dispatch loop.

The caller owns the array, core loop and stage barrier. These bindings reuse
window_worker and its kernels without owning a program or a runtime sequence.
"""
from dataclasses import dataclass
import numpy as np
from ml_dtypes import bfloat16
import conv3x3w as cw
from arena_port import ArenaPort, frame_view
from stage_storage import FrameStorage, StageStorage, StorageType as T, require_integer
from window_kernels import declare_window_kernels
from window_worker import WORKER_KERNELS, create_window_worker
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
STATE, GEO, SUMS = (4,), (4,), (4 + 256,)
STATE_AT = 32 + 4 * PARAMETERS
GEO_AT, SUMS_AT = STATE_AT + 32, STATE_AT + 64
PERSISTENT = SUMS_AT + 4 * SUMS[0]


def window_storage(*, sum_elements=SUMS[0]):
    require_integer(sum_elements, "window sum elements", minimum=4)
    core = StageStorage("window", (
        FrameStorage("in", (WIN, K), T.BF16, 1),
        FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
        FrameStorage("out", (cw.M_CORE, cw.N), T.BF16, 1)), 0xA00)
    memory = StageStorage("window", (
        FrameStorage("in", (cw.ROWS * WIN, K), T.BF16, 1),
        FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
        FrameStorage("out", (TILE_ELEMENTS,), T.BF16, 1)), 0)
    # Compatibility keeps the full sum block to preserve its stream ABI.
    # A separately keyed program may shrink it when no reduction uses it.
    return core, memory, SUMS_AT + 4 * sum_elements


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
    """An output tile whose DMA drains it in PARTS runs."""

    def acquire(self, count):
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=PARTS)
        return frame_view(self.arena, self.placement, 0)

    def release(self, count):
        use_lock(self.release_lock, LockAction.Release, value=PARTS)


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

    def emit(self, barrier=None):
        ie, iff, de, df, oe, of, ready = self.binding.locks
        xp = WindowPort(self.binding.arena, self.layout.frame("in"), iff, ie, self.binding.cursors, 0)
        bp = ArenaPort(self.binding.arena, self.layout.frame("second"), df, de, self.binding.cursors, 1)
        cp = TilePort(self.binding.arena, self.layout.frame("out"), oe, of, self.binding.cursors, 2)
        gate = DispatchGate(ready, (xp, bp)) if barrier is None else ResetInputs(barrier, (xp, bp))
        self.worker(xp, bp, cp, *[self.kernels.get(symbol) for symbol in WORKER_KERNELS],
                    self.binding.parameters, self.state, self.sums, self.geo, gate)


@dataclass(frozen=True)
class WindowStage:
    kernels: dict
    worker: object
    sum_elements: int = SUMS[0]

    def bind(self, binding, core_plan, column, row, *, done=None):
        base = core_plan.stack_bytes
        def persistent(shape, at, name):
            return buffer(binding.tile, np.ndarray[shape, np.dtype[np.int32]], name=f"{name}_{column}_{row}",
                          initial_value=np.zeros(shape, np.int32), address=base + at)
        state, geo, sums = persistent(STATE, STATE_AT, "state"), persistent(GEO, GEO_AT, "geo"), \
            persistent((self.sum_elements,), SUMS_AT, "sums")

        if done is None:
            done = lock(binding.tile, lock_id=7, init=0)
        return BoundWindowCore(binding, core_plan.stage("window"), self.kernels, self.worker, state, geo, sums, done)


def declare_window_stage(kept, selection, *, sum_elements=SUMS[0]):
    require_integer(sum_elements, "window sum elements", minimum=4)
    if sum_elements < SUMS[0] and (selection is None or {"stats", "epilogue"} & set(selection.fragments)):
        raise ValueError("window reductions need the complete sum block")
    kernels = declare_window_kernels(
        cw.KERNEL_SRC,
        {"a": np.ndarray[(WIN, K), np.dtype[bfloat16]], "b": np.ndarray[(K, cw.N // 8), np.dtype[v8bfp16ebs8]],
         "c": np.ndarray[(cw.M_CORE, cw.N), np.dtype[bfloat16]],
         "rtp": np.ndarray[(PARAMETERS,), np.dtype[np.int32]], "state": np.ndarray[STATE, np.dtype[np.int32]],
         "est": np.ndarray[(sum_elements,), np.dtype[np.int32]], "geo": np.ndarray[GEO, np.dtype[np.int32]],
         "i32": np.int32},
        {"DIM_M": cw.M_CORE, "DIM_K": K, "DIM_N": cw.NH, "include": cw.default_aie_kernels(), "WIN_R": WIN,
         "GROUP_OUT": cw.GROUP_OUT_ROWS, "RTP_CORE": cw.RTP_CORE, "RTP_PSTEP": cw.RTP_PSTEP,
         "RTP_PWIN": cw.RTP_PWIN, "RTP_SEG": cw.RTP_SEG, "RTP_EPID": cw.RTP_EPID, "RTP_NPASS": cw.RTP_NPASS,
         "RTP_PU": cw.RTP_PU, "RTP_PNW": cw.RTP_PNW, "RTP_PIT": cw.RTP_PIT, "RTP_QCH": cw.RTP_QCH},
        kept, selection)
    for kernel in kernels.values():
        kernel.resolve()
    core_fn = create_window_worker({
        "EPI": cw.RTP_EPI, "MAT": cw.RTP_MAT, "MAT2": cw.RTP_MAT2, "MATR": cw.RTP_MATR,
        "STAT": cw.RTP_STAT, "COEFB": cw.RTP_COEFB, "COEF": cw.RTP_COEF, "COUNTS": cw.RTP_COUNTS,
        "NPRO": cw.RTP_NPRO, "NTAPS": cw.RTP_NTAPS, "TBASE": cw.RTP_TBASE, "NPASS": cw.RTP_NPASS,
        "MODE": cw.RTP_MODE, "EPID": cw.RTP_EPID, "MSRC": cw.RTP_MSRC, "PRO": cw.RTP_PRO,
        "MINNER": cw.RTP_MINNER, "BDROP": cw.RTP_BDROP, "PCH": cw.RTP_PCH, "PIT": cw.RTP_PIT,
        "PNW": cw.RTP_PNW,
    }, WIN, len(cw.TAPS), selection)
    return WindowStage(kernels, core_fn, sum_elements)
