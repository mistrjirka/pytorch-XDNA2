"""Plain 3x3 conv windows on the shared broadcast/split data path (plan A1).

The unchanged window worker and kernels run over arena ports of
`create_broadcast_split_array` instead of the static window FIFOs: window
chunks reach each core as a per-row split of its column's memory-tile frame,
weight objects as the object broadcast from memory tile (0, 1), output tiles
return through the per-row gather. Shapes and group counts are runtime data;
one image serves every shape. A hardware test, not the production builder.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1] / "xdna_train/_designs"
sys.path.insert(0, str(ROOT))
import conv3x3w as cw
from arena_port import ArenaPort
from broadcast_split_dataflow import create_broadcast_split_array, lock_value_address
from dma_program import ProgramDma
from engine_catalogue import ProgramSelection
from program_resources import write_code_resources
import split_transfers as transfers
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage
from window_kernels import declare_window_kernels
from window_worker import WORKER_KERNELS, create_window_worker
from aie.dialects.aie import AIEDevice, DMAChannelDir as D, LockAction, core, device, use_lock
from aie.dialects.aiex import npu_write32, runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--height", type=int, default=16)
ap.add_argument("--width", type=int, default=16)
ap.add_argument("--chunks", type=int, default=2)
args = ap.parse_args()
WP, _, GROUPS = cw.geometry(args.batch, args.height, args.width)
CHUNKS, K, WIN = args.chunks, cw.K_STEP, cw.WIN_ROWS
if WP > cw.MAX_WIDTH + 2 or GROUPS > 16:
    raise ValueError("this test covers narrow grids of at most 16 groups (one core output task)")
TAPS = 9
OBJ = K * cw.N // 8 * 9                       # one weight object, bytes
WINDOW = WIN * K * 2
TILE = cw.M_CORE * cw.N * 2
# The core reorders its tile into row-major halves by iteration: 16 runs of
# one 512-element block (rows of the block before its 8-channel column blocks).
# Its free lock counts these parts.
PARTS = TILE // 1024
X_BYTES = GROUPS * CHUNKS * cw.GROUP_ROWS * K * 2
B_BYTES = CHUNKS * TAPS * OBJ
C_BYTES = GROUPS * cw.GROUP_OUT_ROWS * cw.N * 2
PARAMETERS = cw.RTP_LEN

core_plan = plan_stage_storage((
    StageStorage("conv", (FrameStorage("in", (WIN, K), T.BF16, 1),
                           FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                           FrameStorage("out", (cw.M_CORE, cw.N), T.BF16, 1)), 0xA00),),
    persistent_bytes=32 + 4 * PARAMETERS)
memory_plan = plan_stage_storage((
    StageStorage("conv", (FrameStorage("in", (cw.ROWS * WIN, K), T.BF16, 1),
                           FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                           FrameStorage("out", (cw.ROWS * cw.M_CORE * cw.N,), T.BF16, 1)), 0),),
    persistent_bytes=0, capacity_bytes=524288)
if not isinstance(core_plan, StoragePlan) or not isinstance(memory_plan, StoragePlan):
    raise ValueError("window profile does not fit", core_plan, memory_plan)
cc, mc = core_plan.stage("conv"), memory_plan.stage("conv")


def stage_parameters(column, row):
    """The compatibility builder's RTP words of a plain dense conv stream.

    TODO(A1 production switch): one shared function with conv3x3w's
    write_params once the builder moves (editing conv3x3w.py now would force a
    rebuild of every cached stream for a test).
    """
    ntaps, tbase, tap_lists = cw.tap_table(0)
    p = [0] * PARAMETERS
    p[0] = GROUPS
    p[cw.RTP_COUNTS] = CHUNKS
    offs = [ty * WP + tx for tl in tap_lists for ty, tx in tl]
    p[cw.RTP_OFFS[0]:cw.RTP_OFFS[0] + len(offs)] = offs
    p[cw.RTP_MODE] = 2
    p[cw.RTP_CORE] = column * cw.ROWS * cw.M_CORE + row * cw.M_CORE
    p[cw.RTP_MINNER] = 1
    p[cw.RTP_MSRC] = 1
    p[cw.RTP_PSTEP] = cw.GROUP_OUT_ROWS
    p[cw.RTP_MATR] = WP + 1
    for c in range(len(cw.TAPS)):
        p[cw.RTP_NTAPS + c] = ntaps[c]
        p[cw.RTP_TBASE + c] = tbase[c]
    p[cw.RTP_NPASS] = 1
    return p


class TilePort(ArenaPort):
    """An output tile whose DMA drains it in PARTS runs."""

    def acquire(self, count):
        from aie.dialects.aie import LockAction, use_lock
        from arena_port import frame_view
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=PARTS)
        return frame_view(self.arena, self.placement, 0)

    def release(self, count):
        from aie.dialects.aie import LockAction, use_lock
        use_lock(self.release_lock, LockAction.Release, value=PARTS)


class DispatchGate:
    """The worker's dispatch barrier on the profile's ready lock.

    The host writes the stage parameters, then sets the ready lock to 1
    (`start_dispatch`); the core takes it before reading them. Every DMA
    chain starts at slot 0, so the cursors reset with it.
    TODO(A1): the worker reads parameters until its last loop (BDROP after
    the last tile); a next dispatch's parameter writes must wait for that.
    """

    def __init__(self, ready, ports):
        self.ready, self.ports = ready, ports

    def wait_for_value(self, value):
        use_lock(self.ready, LockAction.AcquireGreaterEqual, value=value)
        for port in self.ports:
            port.reset()

    def release_with_value(self, value):
        pass


dma = ProgramDma()


def frame(data, count, offset=0, locks=None, dims=None, packet=None):
    return transfers.frame(data, count, offset, locks, dims, packet)


def task(tile, direction, channel, frames, repeat=0, token=False):
    return dma.configure(tile, direction, channel, frames, repeat_count=repeat, issue_token=token)


def byte_type(n):
    return np.ndarray[(n,), np.dtype[np.int8]]


def column_stage(column):
    """Memory-tile and core tasks of one column for the whole stage."""
    from dma_program import DmaLocks
    windows, objects = GROUPS * CHUNKS, GROUPS * CHUNKS * TAPS
    tasks = transfers.memory_transfers(dma, array.memory[column], mc, windows, GROUPS, split=True)
    inp, second, out = cc.frame("in"), cc.frame("second"), cc.frame("out")
    # The core stores a window as 8-channel blocks of all its rows (the
    # compatibility FIFOs' dims_from_stream).
    window_dims = ((WIN, 16), (K // 8, WIN * 16), (16, 1))
    for binding in array.cores[column]:
        ie, iff, de, df, oe, of, _ = binding.locks
        tasks += transfers.finite_slots(dma, binding.tile, D.S2MM, 0, windows, inp.frame.depth, lambda slot, b=binding, ie=ie, iff=iff: [
            frame(b.arena, WINDOW, inp.slot_offset(slot), DmaLocks(ie, iff), window_dims)])
        tasks += transfers.finite_slots(dma, binding.tile, D.S2MM, 1, objects, second.frame.depth, lambda slot, b=binding, de=de, df=df: [
            frame(b.arena, OBJ, second.slot_offset(slot), DmaLocks(de, df))])
        tasks.append(task(binding.tile, D.MM2S, 0, [
            frame(binding.arena, 1024, out.slot_offset(0), DmaLocks(of, oe),
                  ((PARTS, 1024), (8, 16), (8, 128), (16, 1)))], repeat=PARTS * GROUPS - 1))
    if column == 0:  # the object broadcast's memory-tile buffer
        memory, ms = array.memory[0], mc.frame("second")
        ml = memory.locks
        tasks += transfers.finite_slots(dma, memory.tile, D.S2MM, 5, objects, ms.frame.depth, lambda slot: [
            frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[10], ml[11], 4, 4))])
        tasks += transfers.finite_slots(dma, memory.tile, D.MM2S, 2, objects, ms.frame.depth, lambda slot: [
            frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[11], ml[10], 4, 4))])
    return tasks


def group_tasks(x, b, c, group):
    """Shim tasks of one group: windows and outputs per column, objects once."""
    tasks, drains = [], []
    for column in range(cw.COLS):
        base = (group * CHUNKS * cw.GROUP_ROWS + column * cw.ROWS * cw.M_CORE) * K * 2
        tasks.append(task(array.shims[column], D.MM2S, 0, [
            frame(x, cw.ROWS * WINDOW, base,
                  dims=((CHUNKS, cw.GROUP_ROWS * K * 2), (cw.ROWS, cw.M_CORE * K * 2), (WIN, K * 2), (K * 2, 1)))],
            repeat=CHUNKS - 1))
        out = (group * cw.GROUP_OUT_ROWS + column * cw.ROWS * cw.M_CORE) * cw.N * 2
        drain = task(array.shims[column], D.S2MM, 0, [
            frame(c, TILE, out, dims=((cw.ROWS, TILE), (2, cw.NH * 2), (cw.M_CORE, cw.N * 2), (cw.NH * 2, 1)))],
            repeat=cw.ROWS - 1, token=True)
        tasks.append(drain)
        drains.append(drain)
    tasks.append(task(array.shims[0], D.MM2S, 1, [frame(b, B_BYTES)]))
    return tasks, drains


out = args.output
out.mkdir(parents=True)
project = out / "project"
project.mkdir()
selection = ProgramSelection(("conv",), ())
with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def dev():
        global array, kernels
        array = create_broadcast_split_array(core_plan, memory_plan, input_depth=1, second_depth=2,
                                             output_depth=1, parameter_count=PARAMETERS)
        kernels = declare_window_kernels(
            cw.KERNEL_SRC,
            {"a": np.ndarray[(WIN, K), np.dtype[bfloat16]], "b": np.ndarray[(K, cw.N // 8), np.dtype[v8bfp16ebs8]],
             "c": np.ndarray[(cw.M_CORE, cw.N), np.dtype[bfloat16]],
             "rtp": np.ndarray[(PARAMETERS,), np.dtype[np.int32]], "state": np.ndarray[(4,), np.dtype[np.int32]],
             "est": np.ndarray[(260,), np.dtype[np.int32]], "geo": np.ndarray[(4,), np.dtype[np.int32]],
             "i32": np.int32},
            {"DIM_M": cw.M_CORE, "DIM_K": K, "DIM_N": cw.NH, "include": cw.default_aie_kernels(), "WIN_R": WIN,
             "GROUP_OUT": cw.GROUP_OUT_ROWS, "RTP_CORE": cw.RTP_CORE, "RTP_PSTEP": cw.RTP_PSTEP,
             "RTP_PWIN": cw.RTP_PWIN, "RTP_SEG": cw.RTP_SEG, "RTP_EPID": cw.RTP_EPID, "RTP_NPASS": cw.RTP_NPASS,
             "RTP_PU": cw.RTP_PU, "RTP_PNW": cw.RTP_PNW, "RTP_PIT": cw.RTP_PIT, "RTP_QCH": cw.RTP_QCH},
            (), selection)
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
        for column in range(cw.COLS):
            for binding in array.cores[column]:
                @core(binding.tile, stack_size=core_plan.stack_bytes)
                def body():
                    ie, iff, de, df, oe, of, ready = binding.locks
                    xp = ArenaPort(binding.arena, cc.frame("in"), iff, ie, binding.cursors, 0)
                    bp = ArenaPort(binding.arena, cc.frame("second"), df, de, binding.cursors, 1)
                    cp = TilePort(binding.arena, cc.frame("out"), oe, of, binding.cursors, 2)
                    gate = DispatchGate(ready, (xp, bp))
                    for _ in range_(0xFFFFFFFF):
                        core_fn(xp, bp, cp, *[kernels.get(symbol) for symbol in WORKER_KERNELS],
                                binding.parameters, None, None, None, gate)

        @runtime_sequence(byte_type(X_BYTES), byte_type(B_BYTES), byte_type(C_BYTES))
        def sequence(x, b, c):
            # The tile's free lock counts parts; valid only while drained.
            for column in range(cw.COLS):
                for row in range(cw.ROWS):
                    npu_write32(address=lock_value_address(column, row + 2, 4), value=PARTS)
            transfers.start_dispatch(array, stage_parameters)
            stage = [t for column in range(cw.COLS) for t in column_stage(column)]
            dma.start(*stage)
            previous = None
            for group in range(GROUPS):  # two groups' shim tasks in flight (queue depth 4)
                tasks, drains = group_tasks(x, b, c, group)
                dma.start(*tasks)
                if previous is not None:
                    dma.retire_drained(*previous)
                previous = (tasks, drains)
            dma.retire_drained(previous[0] + stage, previous[1])
    ctx.module.operation.verify()
    (out / "generated.mlir").write_text(str(ctx.module))
    for kernel in kernels.values():
        compile_external_kernel(kernel, str(project), "aie2p")
    compile_mlir_module(ctx.module, insts_path=str(out / "program.bin"), xclbin_path=str(out / "program.xclbin"),
                        work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
write_code_resources(project, out / "program.resources.json", "window-shared-plain")
(out / "layout.json").write_text(json.dumps({
    "batch": args.batch, "height": args.height, "width": args.width, "chunks": CHUNKS, "groups": GROUPS,
    "wp": WP, "x_bytes": X_BYTES, "b_bytes": B_BYTES, "c_bytes": C_BYTES,
    "core_arena_bytes": core_plan.arena_bytes, "core_arena_offset": core_plan.arena_offset}, indent=2))
print("WINDOW SHARED IMAGE BUILT", flush=True)
