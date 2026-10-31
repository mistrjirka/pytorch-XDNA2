"""Window engine streams on the shared broadcast/split data path (plan A1).

Replays a compatibility stream's schedule (`conv3x3w.stream_schedule`: the
same stage parameters and shim fills/drains, so every mode's logic is
shared) on `create_broadcast_split_array` instead of the static window
FIFOs. The unchanged window worker and kernels run over arena ports: window
chunks reach each core as a per-row split of its column's memory-tile frame,
B objects as the object broadcast from memory tile (0, 1), output tiles
return through the per-row gather. A hardware test, not yet the production
builder.

usage: build_window_shared_hw.py OUT [conv3x3w stream arguments: --groups G --wp W --chunks C ...]
"""
import argparse
import inspect
import json
from pathlib import Path
import sys
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1] / "xdna_train/_designs"
sys.path.insert(0, str(ROOT))
import conv3x3w as cw
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import create_broadcast_split_array, lock_value_address
from dma_program import DmaLocks, ProgramDma
from program_resources import write_code_resources
import split_transfers as transfers
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage
from window_kernels import declare_window_kernels
from window_worker import WORKER_KERNELS, create_window_worker
from aie.dialects.aie import AIEDevice, DMAChannelDir as D, LockAction, buffer, core, device, use_lock
from aie.dialects.aiex import npu_write32, runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
for name, parameter in inspect.signature(cw.stream_schedule).parameters.items():
    ap.add_argument("--" + name.replace("_", "-"), type=type(parameter.default), default=parameter.default)
args = ap.parse_args()
stream = {name: getattr(args, name) for name in inspect.signature(cw.stream_schedule).parameters}
schedule = cw.stream_schedule(**stream)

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

core_plan = plan_stage_storage((
    StageStorage("window", (FrameStorage("in", (WIN, K), T.BF16, 1),
                             FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                             FrameStorage("out", (cw.M_CORE, cw.N), T.BF16, 1)), 0xA00),),
    persistent_bytes=PERSISTENT)
memory_plan = plan_stage_storage((
    StageStorage("window", (FrameStorage("in", (cw.ROWS * WIN, K), T.BF16, 1),
                             FrameStorage("second", (K, cw.N // 8), T.BFP8, 2),
                             FrameStorage("out", (TILE_ELEMENTS,), T.BF16, 1)), 0),),
    persistent_bytes=0, capacity_bytes=524288)
if not isinstance(core_plan, StoragePlan) or not isinstance(memory_plan, StoragePlan):
    raise ValueError("window profile does not fit", core_plan, memory_plan)
cc, mc = core_plan.stage("window"), memory_plan.stage("window")


def transferred(op):
    """Elements (B: records) one shim op moves."""
    if op.chain is not None and op.chain.parts is not None:
        return sum(int(np.prod(tap.sizes)) for _, tap in op.chain.parts)
    taps = op.chain.taps if op.chain is not None else [op.tap]
    return sum(int(np.prod(tap.sizes)) for tap in taps)


def frames_per_column():
    """Objects per FIFO end over the stream: (A, C) per column and B."""
    windows, tiles, objects = [0] * cw.COLS, [0] * cw.COLS, 0
    for op in schedule.ops:
        if op.kind not in ("fill", "drain"):
            continue
        kind, column = op.fifo
        n = transferred(op)
        unit = {"A": WINDOW_ELEMENTS, "C": TILE_ELEMENTS, "B": OBJECT_RECORDS}.get(kind)
        if unit is None:
            # TODO(A1): the DMA-only copy path (merge, split, fold, unfold)
            # needs a memory-tile route to shim S2MM 1 in the profile.
            raise NotImplementedError(f"{kind}: no copy path on the shared profile yet")
        if n % unit:
            raise ValueError(f"{kind} transfer of {n} is not whole frames of {unit}")
        if kind == "A":
            windows[column] += n // unit
        elif kind == "C":
            tiles[column] += n // unit
        else:
            objects += n // unit
    return windows, tiles, objects


class TilePort(ArenaPort):
    """An output tile whose DMA drains it in PARTS runs."""

    def acquire(self, count):
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=PARTS)
        return frame_view(self.arena, self.placement, 0)

    def release(self, count):
        use_lock(self.release_lock, LockAction.Release, value=PARTS)


class DispatchGate:
    """The worker's dispatch barrier on the profile's ready lock.

    The host writes the stage parameters, then sets the ready lock to 1; the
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


dma = ProgramDma()


def frame(data, count, offset=0, locks=None, dims=None, packet=None):
    return transfers.frame(data, count, offset, locks, dims, packet)


def slot_tasks(tile, direction, channel, count, depth, slot_frames):
    """`finite_slots` in pieces within one task's 256 runs."""
    tasks, step = [], 256 * depth
    for start in range(0, count, step):
        tasks += transfers.finite_slots(dma, tile, direction, channel, min(step, count - start), depth, slot_frames)
    return tasks


def column_stage(column, windows, tiles, objects):
    """Memory-tile and core tasks of one column for the whole stream."""
    tasks = []
    memory, ml = array.memory[column], array.memory[column].locks
    mi, mo = mc.frame("in"), mc.frame("out")
    part, row_bytes = mi.frame.frame_bytes // 4, mo.frame.frame_bytes // 4
    tasks += slot_tasks(memory.tile, D.S2MM, 4, windows, mi.frame.depth, lambda slot: [
        frame(memory.arena, mi.frame.frame_bytes, mi.slot_offset(slot), DmaLocks(ml[0], ml[1], 4, 4))])
    tasks += slot_tasks(memory.tile, D.MM2S, 0, windows, mi.frame.depth, lambda slot: [
        frame(memory.arena, part, mi.slot_offset(slot) + row * part, DmaLocks(ml[1], ml[0]),
              packet=(0, transfers.PACKET_ROWS[row])) for row in range(4)])
    for row in range(4):
        tasks += slot_tasks(memory.tile, D.S2MM, row, tiles, mo.frame.depth, lambda slot, row=row: [
            frame(memory.arena, row_bytes, mo.slot_offset(slot) + row * row_bytes, DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row]))])
    tasks += slot_tasks(memory.tile, D.MM2S, 1, tiles, mo.frame.depth, lambda slot: [
        frame(memory.arena, row_bytes, mo.slot_offset(slot) + row * row_bytes, DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row]))
        for row in range(4)])
    inp, second, out = cc.frame("in"), cc.frame("second"), cc.frame("out")
    # The core stores a window as 8-channel blocks of all its rows (the
    # compatibility FIFOs' dims_from_stream).
    window_dims = ((WIN, 16), (K // 8, WIN * 16), (16, 1))
    for binding in array.cores[column]:
        ie, iff, de, df, oe, of, _ = binding.locks
        tasks += slot_tasks(binding.tile, D.S2MM, 0, windows, inp.frame.depth, lambda slot, b=binding, ie=ie, iff=iff: [
            frame(b.arena, WINDOW, inp.slot_offset(slot), DmaLocks(ie, iff), window_dims)])
        tasks += slot_tasks(binding.tile, D.S2MM, 1, objects, second.frame.depth, lambda slot, b=binding, de=de, df=df: [
            frame(b.arena, OBJ, second.slot_offset(slot), DmaLocks(de, df))])
        for start in range(0, tiles, 16):  # TODO(A1): rings for more than 4 tasks of 16 tiles
            n = min(16, tiles - start)
            tasks.append(dma.configure(binding.tile, D.MM2S, 0, [
                frame(binding.arena, 1024, out.slot_offset(0), DmaLocks(of, oe),
                      ((PARTS, 1024), (8, 16), (8, 128), (16, 1)))], repeat_count=PARTS * n - 1))
    if column == 0:  # the object broadcast's memory-tile buffer
        ms = mc.frame("second")
        tasks += slot_tasks(memory.tile, D.S2MM, 5, objects, ms.frame.depth, lambda slot: [
            frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[10], ml[11], 4, 4))])
        tasks += slot_tasks(memory.tile, D.MM2S, 2, objects, ms.frame.depth, lambda slot: [
            frame(memory.arena, OBJ, ms.slot_offset(slot), DmaLocks(ml[11], ml[10], 4, 4))])
    return tasks


def shim_task(op, tensors):
    """One schedule fill/drain as a shim task of the profile's channels."""
    kind, column = op.fifo
    shim = array.shims[column]
    direction, channel = {"A": (D.MM2S, 0), "B": (D.MM2S, 1), "C": (D.S2MM, 0)}[kind]

    def bd(data, tap, whole):
        sizes, strides = list(tap.sizes), list(tap.strides)
        n = int(np.prod(sizes[1:])) if whole else int(np.prod(sizes[-3:]))
        return frame(data, n, int(tap.offset), dims=list(zip(sizes, strides)))

    token = op.wait or kind == "C"
    if op.chain is None:  # one BD; its leading size repeats it (IRON's single-BD task)
        repeat = max(op.tap.sizes[0] - 1, 0)
        return dma.configure(shim, direction, channel, [bd(tensors[op._rt_data], op.tap, True)],
                             repeat_count=repeat, issue_token=token)
    if op.chain.parts is not None:
        frames = [bd(tensors[t], tap, False) for t, tap in op.chain.parts]
    else:
        frames = [bd(tensors[op._rt_data], tap, False) for tap in op.chain.taps]
    return dma.configure(shim, direction, channel, frames, issue_token=op.chain.wait or token)


out = args.output
out.mkdir(parents=True)
project = out / "project"
project.mkdir()
windows, tiles, objects = frames_per_column()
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
             "rtp": np.ndarray[(PARAMETERS,), np.dtype[np.int32]], "state": np.ndarray[STATE, np.dtype[np.int32]],
             "est": np.ndarray[SUMS, np.dtype[np.int32]], "geo": np.ndarray[GEO, np.dtype[np.int32]],
             "i32": np.int32},
            {"DIM_M": cw.M_CORE, "DIM_K": K, "DIM_N": cw.NH, "include": cw.default_aie_kernels(), "WIN_R": WIN,
             "GROUP_OUT": cw.GROUP_OUT_ROWS, "RTP_CORE": cw.RTP_CORE, "RTP_PSTEP": cw.RTP_PSTEP,
             "RTP_PWIN": cw.RTP_PWIN, "RTP_SEG": cw.RTP_SEG, "RTP_EPID": cw.RTP_EPID, "RTP_NPASS": cw.RTP_NPASS,
             "RTP_PU": cw.RTP_PU, "RTP_PNW": cw.RTP_PNW, "RTP_PIT": cw.RTP_PIT, "RTP_QCH": cw.RTP_QCH},
            schedule.kept, schedule.selection)
        for kernel in kernels.values():
            kernel.resolve()
        core_fn = create_window_worker({
            "EPI": cw.RTP_EPI, "MAT": cw.RTP_MAT, "MAT2": cw.RTP_MAT2, "MATR": cw.RTP_MATR,
            "STAT": cw.RTP_STAT, "COEFB": cw.RTP_COEFB, "COEF": cw.RTP_COEF, "COUNTS": cw.RTP_COUNTS,
            "NPRO": cw.RTP_NPRO, "NTAPS": cw.RTP_NTAPS, "TBASE": cw.RTP_TBASE, "NPASS": cw.RTP_NPASS,
            "MODE": cw.RTP_MODE, "EPID": cw.RTP_EPID, "MSRC": cw.RTP_MSRC, "PRO": cw.RTP_PRO,
            "MINNER": cw.RTP_MINNER, "BDROP": cw.RTP_BDROP, "PCH": cw.RTP_PCH, "PIT": cw.RTP_PIT,
            "PNW": cw.RTP_PNW,
        }, WIN, len(cw.TAPS), schedule.selection)
        base = core_plan.stack_bytes
        for column in range(cw.COLS):
            for row, binding in enumerate(array.cores[column]):
                def persistent(shape, at, name):
                    return buffer(binding.tile, np.ndarray[shape, np.dtype[np.int32]], name=f"{name}_{column}_{row}",
                                  initial_value=np.zeros(shape, np.int32), address=base + at)
                state, geo, sums = persistent(STATE, STATE_AT, "state"), persistent(GEO, GEO_AT, "geo"), \
                    persistent(SUMS, SUMS_AT, "sums")

                @core(binding.tile, stack_size=core_plan.stack_bytes)
                def body():
                    ie, iff, de, df, oe, of, ready = binding.locks
                    xp = ArenaPort(binding.arena, cc.frame("in"), iff, ie, binding.cursors, 0)
                    bp = ArenaPort(binding.arena, cc.frame("second"), df, de, binding.cursors, 1)
                    cp = TilePort(binding.arena, cc.frame("out"), oe, of, binding.cursors, 2)
                    gate = DispatchGate(ready, (xp, bp))
                    for _ in range_(0xFFFFFFFF):
                        core_fn(xp, bp, cp, *[kernels.get(symbol) for symbol in WORKER_KERNELS],
                                binding.parameters, state, sums, geo, gate)

        @runtime_sequence(schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, schedule.S_ty)
        def sequence(x, b, c, xe, s):
            tensors = {"x": x, "b": b, "c": c, "xe": xe, "s": s}
            # The tile's free lock counts parts; valid only while drained.
            for column in range(cw.COLS):
                for row in range(cw.ROWS):
                    npu_write32(address=lock_value_address(column, row + 2, 4), value=PARTS)
            for column in range(cw.COLS):
                for row, binding in enumerate(array.cores[column]):
                    for index, value in schedule.params[row * cw.COLS + column]:
                        binding.parameters[index] = value
            for column in range(cw.COLS):
                for row in range(cw.ROWS):
                    npu_write32(address=lock_value_address(column, row + 2, 6), value=1)
            stage = [t for column in range(cw.COLS) for t in column_stage(column, windows[column], tiles[column], objects)]
            dma.start(*stage)
            groups, finishes = {}, [op.group for op in schedule.ops if op.kind == "finish"]
            for op in schedule.ops:
                if op.kind == "group":
                    groups[op.group] = []
                elif op.kind == "finish":
                    tasks = groups.pop(op.group)
                    drains = [t for t in tasks if t.lease.channel.direction.name == "S2MM"]
                    if op.group == finishes[-1]:  # the stream's last barrier also retires the stage
                        dma.retire_drained(tasks + stage, drains)
                    elif drains:
                        dma.retire_drained(tasks, drains)
                    else:
                        dma.retire_sources(tasks)
                else:
                    task = shim_task(op, tensors)
                    dma.start(task)
                    groups[op.group].append(task)
            assert not groups, "every task group finishes"
    ctx.module.operation.verify()
    (out / "generated.mlir").write_text(str(ctx.module))
    for kernel in kernels.values():
        compile_external_kernel(kernel, str(project), "aie2p")
    compile_mlir_module(ctx.module, insts_path=str(out / "program.bin"), xclbin_path=str(out / "program.xclbin"),
                        work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
write_code_resources(project, out / "program.resources.json", "window-shared")


def nbytes(ty):
    shape, dtype = ty.__args__[0], ty.__args__[1].__args__[0]
    return int(np.prod(shape)) * (9 if dtype is v8bfp16ebs8 else np.dtype(dtype).itemsize)


(out / "layout.json").write_text(json.dumps({
    "stream": stream,
    "key": cw.stream_key(*[stream[n] for n in inspect.signature(cw.stream_key).parameters])
    + ("__" + schedule.selection.identity if schedule.selection else ""),
    "compat_image": (f"conv3x3w-{schedule.selection.identity}.xclbin" if schedule.selection
                     else cw.xclbin_name(stream["program"])),
    "bytes": [nbytes(t) for t in (schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, schedule.S_ty)],
    "windows": windows, "tiles": tiles, "objects": objects,
    "core_arena": [core_plan.arena_offset, core_plan.arena_bytes]}, indent=2))
print("WINDOW SHARED IMAGE BUILT", flush=True)
