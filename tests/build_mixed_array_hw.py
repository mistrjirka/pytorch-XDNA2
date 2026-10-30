"""Complete 128x128 3x3 dW -> Adam -> weight packs on one shared array.

Shapes and stage counts are runtime data. This is a hardware integration test,
not a replacement for whole-step planning or a network-specific kernel.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1] / "xdna_train/_designs"
sys.path.insert(0, str(ROOT))
from adam import default_aie_kernels, pack_rows, state_chunks
from adam_engine import declare_adam_kernels, emit_adam, emit_pack
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import (INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS,
                                      create_broadcast_split_array, lock_value_address)
from dma_program import DmaFrame, DmaLocks, ProgramDma
from dw_engine import declare_dw_kernels, emit_dw
from program_resources import write_code_resources
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage
from aie.dialects.aie import AIEDevice, DMAChannelDir as D, LockAction, core, device, use_lock
from aie.dialects.aiex import npu_write32, runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("--height", type=int, default=8)
ap.add_argument("--width", type=int, default=8)
args = ap.parse_args()
if min(args.height, args.width) < 1:
    raise ValueError("image dimensions must be positive")
WP = args.width + 2
STEPS = ((args.height - 1) * WP + args.width + 63) // 64
CHUNKS = state_chunks(128, 128)
ROUNDS = CHUNKS // 32
X_ROWS, Y_ROWS = STEPS * 64 + 2 * WP + 2, STEPS * 64 + WP + 1
STATE_BYTES = CHUNKS * 10240
SCRATCH_BASE, F_BASE = 40960, 49152
WEIGHT_BYTES = 21 * 9216
D_BASE = (F_BASE + WEIGHT_BYTES + 4095) // 4096 * 4096
WORK_BYTES = (D_BASE + WEIGHT_BYTES + 4095) // 4096 * 4096

core_plan = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (66, 64), T.BF16, 2),
                         FrameStorage("second", (64, 32), T.BF16, 2),
                         FrameStorage("out", (6144,), T.F32),
                         FrameStorage("scratch", (256,), T.BFP8)), 3072),
    StageStorage("state", (FrameStorage("in", (5120,), T.BF16, 2),
                            FrameStorage("out", (3072,), T.BF16, 2),
                            FrameStorage("params", (8,), T.F32)), 8192)), persistent_bytes=64)
memory_plan = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (66, 64), T.BF16, 2),
                         FrameStorage("second", (4, 64, 32), T.BF16, 2),
                         FrameStorage("out", (4, 6144), T.F32)), 0),
    StageStorage("state", (FrameStorage("in", (4, 5120), T.BF16, 2),
                            FrameStorage("out", (4, 3072), T.BF16, 2)), 0)),
    persistent_bytes=0, capacity_bytes=524288)
if not isinstance(core_plan, StoragePlan) or not isinstance(memory_plan, StoragePlan):
    raise ValueError("mixed profile does not fit", core_plan, memory_plan)
cd, cs = core_plan.stage("dw"), core_plan.stage("state")
md, ms = memory_plan.stage("dw"), memory_plan.stage("state")
pack_plan = pack_rows(128, 128, 21, 21)
if any(len(pack_plan[k]) > 8 or any(g["nt"] != 1 for g in pack_plan[k]) for k in ("fwd", "dx")):
    raise ValueError("this small test expects one tap group per column")


def byte_type(n):
    return np.ndarray[(n,), np.dtype[np.int8]]


dma = ProgramDma()


def frame(data, count, offset=0, locks=None, dims=None, packet=None):
    return DmaFrame(data, count, offset, packet, locks, tuple(dims) if dims else None)


def task(tile, direction, channel, frames, repeat=0, token=False):
    return dma.configure(tile, direction, channel, frames, repeat_count=repeat, issue_token=token)


def finite_slots(tile, direction, channel, count, depth, slot_frames):
    """Finite chains over `count` slot uses: full rings plus a tail.

    `slot_frames(slot)` lists one slot use's frames (several for a split or
    interleaved inputs). Never reset a DMA channel on live storage instead.
    """
    whole, tail = divmod(count, depth)
    result = []
    if whole:
        result.append(task(tile, direction, channel,
                           [f for slot in range(depth) for f in slot_frames(slot)], repeat=whole - 1))
    if tail:
        result.append(task(tile, direction, channel, [f for slot in range(tail) for f in slot_frames(slot)]))
    return result


def finite_frames(tile, direction, channel, count, depth, make_slot):
    return finite_slots(tile, direction, channel, count, depth, lambda slot: [make_slot(slot)])


def grouped_frames(tile, direction, channel, count, placement, make_row):
    return finite_slots(tile, direction, channel, count, placement.frame.depth,
                        lambda slot: [make_row(slot, row) for row in range(4)])


def core_transfers(column, layout, incoming, outgoing, input_dims=None, second_dims=None):
    """Core input 0 takes each slot's frame, then its second-input frame if any."""
    tasks = []
    for binding in array.cores[column]:
        ie, iff, de, df, oe, of, ready = binding.locks
        inp, out = layout.frame("in"), layout.frame("out")
        second = layout.frame("second") if second_dims else None

        def slot_frames(slot):
            frames = [frame(binding.arena, inp.frame.frame_bytes, inp.slot_offset(slot), DmaLocks(ie, iff), input_dims)]
            if second is not None:
                frames.append(frame(binding.arena, second.frame.frame_bytes, second.slot_offset(slot),
                                    DmaLocks(de, df), second_dims))
            return frames
        tasks += finite_slots(binding.tile, D.S2MM, 0, incoming, inp.frame.depth, slot_frames)
        tasks += finite_frames(binding.tile, D.MM2S, 0, outgoing, out.frame.depth,
                               lambda slot: frame(binding.arena, out.frame.frame_bytes, out.slot_offset(slot),
                                                  DmaLocks(of, oe)))
    return tasks


def memory_transfers(column, layout, incoming, outgoing, split):
    binding = array.memory[column]
    arena, ml = binding.arena, binding.locks
    inp, out = layout.frame("in"), layout.frame("out")
    tasks = finite_frames(binding.tile, D.S2MM, 4, incoming, inp.frame.depth,
                          lambda slot: frame(arena, inp.frame.frame_bytes, inp.slot_offset(slot),
                                             DmaLocks(ml[0], ml[1], INPUT_PARTS, INPUT_PARTS)))
    if split:
        tasks += grouped_frames(binding.tile, D.MM2S, 0, incoming, inp,
                                lambda slot, row: frame(arena, inp.frame.frame_bytes // 4,
                                    inp.slot_offset(slot) + row * inp.frame.frame_bytes // 4,
                                    DmaLocks(ml[1], ml[0]),
                                    packet=(0, PACKET_ROWS[row])))
    else:
        # Broadcast the window, then each row's own slice of the second input.
        second = layout.frame("second")
        tasks += finite_frames(binding.tile, D.S2MM, 5, incoming, second.frame.depth,
                               lambda slot: frame(arena, second.frame.frame_bytes, second.slot_offset(slot),
                                                  DmaLocks(ml[10], ml[11], INPUT_PARTS, INPUT_PARTS)))
        part = second.frame.frame_bytes // INPUT_PARTS
        tasks += finite_slots(binding.tile, D.MM2S, 0, incoming, inp.frame.depth, lambda slot: [
            frame(arena, inp.frame.frame_bytes, inp.slot_offset(slot),
                  DmaLocks(ml[1], ml[0], INPUT_PARTS, INPUT_PARTS), packet=(0, PACKET_BROADCAST)),
            *(frame(arena, part, second.slot_offset(slot) + row * part, DmaLocks(ml[11], ml[10]),
                    packet=(0, PACKET_ROWS[row])) for row in range(4))])
    for row in range(4):
        tasks += finite_frames(binding.tile, D.S2MM, row, outgoing, out.frame.depth,
                               lambda slot: frame(arena, out.frame.frame_bytes // 4,
                                    out.slot_offset(slot) + row * out.frame.frame_bytes // 4,
                                    DmaLocks(ml[2 + 2 * row], ml[3 + 2 * row])))
    tasks += grouped_frames(binding.tile, D.MM2S, 1, outgoing, out,
                            lambda slot, row: frame(arena, out.frame.frame_bytes // 4,
                                out.slot_offset(slot) + row * out.frame.frame_bytes // 4,
                                DmaLocks(ml[3 + 2 * row], ml[2 + 2 * row])))
    return tasks


def output_depth(depth):
    for column in range(8):
        for row in range(4):
            npu_write32(address=lock_value_address(column, row + 2, 4), value=depth)
            npu_write32(address=lock_value_address(column, 1, 2 + 2 * row), value=depth)


out = args.output
out.mkdir(parents=True)
project = out / "project"
project.mkdir()
kernels = []
with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def dev():
        global array
        array = create_broadcast_split_array(core_plan, memory_plan,
                                             input_depth=2, second_depth=2, output_depth=1)
        dw = declare_dw_kernels(ROOT / "conv3x3w_dw_kernel.cc", {
            "x": np.ndarray[(66, 64), np.dtype[bfloat16]],
            "dy": np.ndarray[(64, 32), np.dtype[bfloat16]],
            "acc": np.ndarray[(6144,), np.dtype[np.float32]],
            "scratch": np.ndarray[(256,), np.dtype[v8bfp16ebs8]]}, default_aie_kernels(), 66)
        ad = declare_adam_kernels(ROOT / "adam_kernel.cc", {
            "state": np.ndarray[(5120,), np.dtype[bfloat16]],
            "output": np.ndarray[(3072,), np.dtype[bfloat16]],
            "params": np.ndarray[(8,), np.dtype[np.float32]], "i32": np.int32}, default_aie_kernels())
        kernels.extend([*dw.values(), *ad.values()])
        for kernel in kernels:
            kernel.resolve()
        for column in range(8):
            for row, binding in enumerate(array.cores[column]):
                @core(binding.tile, stack_size=core_plan.stack_bytes)
                def body():
                    ie, iff, de, df, oe, of, ready = binding.locks
                    xp = ArenaPort(binding.arena, cd.frame("in"), iff, ie, binding.cursors, 0)
                    yp = ArenaPort(binding.arena, cd.frame("second"), df, de, binding.cursors, 1)
                    cp = ArenaPort(binding.arena, cd.frame("out"), oe, of, binding.cursors, 2)
                    sp = ArenaPort(binding.arena, cs.frame("in"), iff, ie, binding.cursors, 0)
                    op = ArenaPort(binding.arena, cs.frame("out"), oe, of, binding.cursors, 2)
                    scratch = frame_view(binding.arena, cd.frame("scratch"))
                    params = frame_view(binding.arena, cs.frame("params"))
                    for _ in range_(0xFFFFFFFF):
                        use_lock(ready, LockAction.AcquireGreaterEqual, value=1)
                        counts = tuple(binding.parameters[i] for i in range(4))
                        if column < 6:
                            xp.reset(); yp.reset(); cp.reset()
                            emit_dw(xp, yp, cp, dw["zero_dw_f32"], dw["dw_window"], scratch, counts[0])
                        sp.reset(); op.reset()
                        emit_adam(sp, op, ad["adam_chunk"], ad["adam_params"], params, counts[1])
                        sp.reset(); op.reset()
                        emit_pack(sp, op, ad["pack_half"], counts[2], counts[3])
        @runtime_sequence(byte_type(X_ROWS * 256), byte_type(Y_ROWS * 256), byte_type(STATE_BYTES), byte_type(WORK_BYTES))
        def sequence(x, y, state, work):
            output_depth(1)
            for column in range(8):
                for row, binding in enumerate(array.cores[column]):
                    values = (STEPS, ROUNDS, 2 if column < len(pack_plan["fwd"]) else 0,
                              2 if column < len(pack_plan["dx"]) else 0)
                    for index, value in enumerate(values):
                        binding.parameters[index] = value
                    npu_write32(address=lock_value_address(column, row + 2, 6), value=1)
            pending, drains = [], []
            for column in range(6):
                pending += core_transfers(column, cd, STEPS, 1, ((66, 16), (8, 66 * 16), (16, 1)),
                                          ((64, 16), (4, 64 * 16), (16, 1)))
                pending += memory_transfers(column, md, STEPS, 1, False)
                # Each column reads the whole dY tile, laid out as four row slices.
                pending.append(task(array.shims[column], D.MM2S, 1,
                    [frame(y, 16384, (WP + 1) * 256,
                           dims=((STEPS, 64 * 256), (4, 64), (64, 256), (64, 1)))], repeat=STEPS - 1))
                channel_chunk, dy = divmod(column, 3)
                pending.append(task(array.shims[column], D.MM2S, 0,
                    [frame(x, 8448, dy * WP * 256 + channel_chunk * 128,
                           dims=((STEPS, 64 * 256), (66, 256), (4, 32), (32, 1)))], repeat=STEPS - 1))
                # Each core's 3 dx x 2 halves go straight into canonical G.
                first = (channel_chunk * 9 + 3 * dy) * 8
                for row in range(4):
                    drain = task(array.shims[column], D.S2MM, 0,
                        [frame(state, 8192, (first + 2 * row) * 10240,
                               dims=((3, 8 * 10240), (2, 10240), (2, 2048), (2048, 1)))], repeat=2, token=True)
                    pending.append(drain); drains.append(drain)
            dma.start(*pending); dma.retire_drained(pending, drains)
            output_depth(2)
            pending, drains = [], []
            for column in range(8):
                pending += core_transfers(column, cs, ROUNDS + 1, ROUNDS)
                pending += memory_transfers(column, ms, ROUNDS + 1, ROUNDS, True)
                pending.append(task(array.shims[column], D.MM2S, 0, [frame(work, 40960)]))
                pending.append(task(array.shims[column], D.MM2S, 0,
                    [frame(state, 40960, column * 4 * 10240,
                           dims=((ROUNDS, 32 * 10240), (4, 10240), (5, 2048), (2048, 1)))], repeat=ROUNDS - 1))
                drain = task(array.shims[column], D.S2MM, 0,
                    [frame(state, 24576, column * 4 * 10240 + 4096,
                           dims=((ROUNDS, 32 * 10240), (4, 10240), (3, 2048), (2048, 1)))], repeat=ROUNDS - 1, token=True)
                pending.append(drain); drains.append(drain)
            dma.start(*pending); dma.retire_drained(pending, drains)
            for kind, base in (("fwd", F_BASE), ("dx", D_BASE)):
                upstream = []
                for column, group in enumerate(pack_plan[kind]):
                    upstream += core_transfers(column, cs, 2, 2)
                    upstream += memory_transfers(column, ms, 2, 2, True)
                dma.start(*upstream)
                for half in range(2):
                    pending, drains = [], []
                    for column, group in enumerate(pack_plan[kind]):
                        for chunk, addr in group["rows"]:
                            src = (chunk + group["offs"][half][0]) * 10240 if chunk is not None else 0
                            pending.append(task(array.shims[column], D.MM2S, 0,
                                [frame(state, 10240, src + 4096, dims=((5, 10240), (2, 1024), (1024, 1)))]))
                        writes = []
                        for chunk, addr in group["rows"]:
                            target = base + addr + half * 4608 if chunk is not None else SCRATCH_BASE
                            writes += [frame(work, 4608, target), frame(work, 1536, SCRATCH_BASE + 4608)]
                        drain = task(array.shims[column], D.S2MM, 0, writes, token=True)
                        pending.append(drain); drains.append(drain)
                    dma.start(*pending)
                    dma.retire_drained(pending + (upstream if half == 1 else []), drains)
    ctx.module.operation.verify()
    (out / "generated.mlir").write_text(str(ctx.module))
    for kernel in kernels:
        compile_external_kernel(kernel, str(project), "aie2p")
    compile_mlir_module(ctx.module, insts_path=str(out / "program.bin"), xclbin_path=str(out / "program.xclbin"),
                        work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
write_code_resources(project, out / "program.resources.json", "mixed-array-dw-adam-pack")
(out / "layout.json").write_text(json.dumps({
    "height": args.height, "width": args.width, "x_rows": X_ROWS, "y_rows": Y_ROWS,
    "steps": STEPS, "chunks": CHUNKS, "state_bytes": STATE_BYTES, "work_bytes": WORK_BYTES,
    "forward_base": F_BASE, "backward_base": D_BASE, "weight_bytes": WEIGHT_BYTES,
    "core_arena_bytes": core_plan.arena_bytes, "memory_arena_bytes": memory_plan.arena_bytes}, indent=2))
print("MIXED ARRAY NUMERICAL IMAGE BUILT", flush=True)
