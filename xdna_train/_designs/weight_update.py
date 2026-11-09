"""weight_update: dW, Adam and weight-pack stages in one program on XDNA2.

One core image holds the weight-gradient engine (columns 0-5), the Adam
engine and the forward/dX weight packs (all 32 cores) on the shared
broadcast/split data path. A step's dW passes and its optimizer submission
then run on one program, with no switch between them. Each stream enables
only its own stages through runtime parameters, so the core code is the same
for every shape. dW streams keep conv3x3w_dw's arguments (X, D, C) and
layouts, Adam streams keep adam's (S, P, O, F, D) and state order.

Core memory: the stages alias one arena; the stack is Adam's (its inline
float math spills). Conv-family engines cannot join this image: their 60 KB
window arena plus this stack exceeds 64 KB (a data-memory split, case A).

Build: python weight_update.py --out DIR dw --groups G --wp W --chunks C --cochunks D --ci-pass P --co-pass Q
       python weight_update.py --out DIR adam --chunks N --cin I --cout O --f-obs F --d-obs D
"""
import argparse
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import adam as adam_layout
import conv3x3w_dw as dw_layout
from adam_engine import declare_adam_kernels, emit_adam, emit_pack
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import create_broadcast_split_array
from dma_program import ProgramDma
from dw_engine import declare_dw_kernels, emit_dw
from program_build import build_stream
from split_transfers import (core_outputs, core_transfers, frame, input_rings, memory_outputs, memory_transfers,
                             output_depth, start_dispatch)
from stage_storage import FrameStorage, StageStorage, StoragePlan, StorageType as T, plan_stage_storage

DW_KERNEL = Path(__file__).resolve().parent / "conv3x3w_dw_kernel.cc"
ADAM_KERNEL = Path(__file__).resolve().parent / "adam_kernel.cc"
IMAGE = "weight_update.xclbin"

STEP, WIN, K_STEP, CO_ROW = dw_layout.STEP, dw_layout.WIN, dw_layout.K_STEP, dw_layout.CO_ROW
ACC, SPG = dw_layout.ACC, dw_layout.STEPS_PER_GROUP
GROUP_OUT_ROWS, GROUP_ROWS = dw_layout.GROUP_OUT_ROWS, dw_layout.GROUP_ROWS
DW_COLS, STATE_CHUNK = dw_layout.COLS, dw_layout.STATE_CHUNK_F32
CHUNK, IN_OBJ, OUT_OBJ, PRM = adam_layout.CHUNK, adam_layout.IN_OBJ, adam_layout.OUT_OBJ, adam_layout.PRM
OBJ, HALF, CORES, MAX_ITER = adam_layout.OBJ, adam_layout.HALF, adam_layout.CORES, adam_layout.MAX_ITER
# dw enable, dw steps, adam enable, adam rounds, forward pack steps, dX pack steps
PARAMETERS = 6

CORE_PLAN = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (WIN, K_STEP), T.BF16, 2),
                        FrameStorage("second", (STEP, CO_ROW), T.BF16, 2),
                        FrameStorage("out", (ACC,), T.F32),
                        FrameStorage("scratch", (4 * STEP,), T.BFP8)), 0xC00),
    StageStorage("state", (FrameStorage("in", (IN_OBJ,), T.BF16, 2),
                           FrameStorage("out", (OUT_OBJ,), T.BF16, 2),
                           FrameStorage("params", (PRM,), T.F32)), 0x2000)), persistent_bytes=64)
# The column's dY slot holds both 64-channel chunks of the pass, [chunk][pixel][64];
# each core row's 32 channels leave it as a strided slice.
MEMORY_PLAN = plan_stage_storage((
    StageStorage("dw", (FrameStorage("in", (WIN, K_STEP), T.BF16, 2),
                        FrameStorage("second", (2, STEP, K_STEP), T.BF16, 2),
                        FrameStorage("out", (4, ACC), T.F32)), 0),
    StageStorage("state", (FrameStorage("in", (4, IN_OBJ), T.BF16, 2),
                           FrameStorage("out", (4, OUT_OBJ), T.BF16, 2)), 0)),
    persistent_bytes=0, capacity_bytes=524288)
if not isinstance(CORE_PLAN, StoragePlan) or not isinstance(MEMORY_PLAN, StoragePlan):
    raise ValueError("weight-update stages do not fit", CORE_PLAN, MEMORY_PLAN)
# Rows arrive row-major; the kernels read 8-channel blocks (byte units).
X_CORE_DIMS = ((WIN, 16), (K_STEP // 8, WIN * 16), (16, 1))
D_CORE_DIMS = ((STEP, 16), (CO_ROW // 8, STEP * 16), (16, 1))


def dy_slice(row):
    """Core row q's 32 output channels: chunk q // 2, channels 32 (q % 2)."""
    return (row // 2) * STEP * K_STEP * 2 + (row % 2) * CO_ROW * 2, ((STEP, K_STEP * 2), (CO_ROW * 2, 1)), STEP * CO_ROW * 2


def array_type(n, dtype):
    return np.ndarray[(n,), np.dtype[dtype]]


def emit_image():
    """Allocate the data path and every core's stage loop. Call inside a device."""
    from aie.dialects.aie import LockAction, core, use_lock
    from aie.dialects.aiex import v8bfp16ebs8
    from aie.iron.controlflow import range_

    array = create_broadcast_split_array(CORE_PLAN, MEMORY_PLAN, input_depth=2, second_depth=2,
                                         output_depth=1, parameter_count=PARAMETERS)
    include = dw_layout.default_aie_kernels()
    dw = declare_dw_kernels(DW_KERNEL, {
        "x": np.ndarray[(WIN, K_STEP), np.dtype[bfloat16]], "dy": np.ndarray[(STEP, CO_ROW), np.dtype[bfloat16]],
        "acc": np.ndarray[(ACC,), np.dtype[np.float32]], "scratch": np.ndarray[(4 * STEP,), np.dtype[v8bfp16ebs8]]},
        include, WIN)
    ad = declare_adam_kernels(ADAM_KERNEL, {
        "state": np.ndarray[(IN_OBJ,), np.dtype[bfloat16]], "output": np.ndarray[(OUT_OBJ,), np.dtype[bfloat16]],
        "params": np.ndarray[(PRM,), np.dtype[np.float32]], "i32": np.int32}, include)
    kernels = [*dw.values(), *ad.values()]
    for kernel in kernels:
        kernel.resolve()
    cd, cs = CORE_PLAN.stage("dw"), CORE_PLAN.stage("state")
    for column in range(8):
        for binding in array.cores[column]:
            # The decorator runs the body at once, so the loop variable is current.
            @core(binding.tile, stack_size=CORE_PLAN.stack_bytes)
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
                    # Gate the dispatch before any output acquire (dW zeroes its
                    # output before reading input), then capture every count.
                    use_lock(ready, LockAction.AcquireGreaterEqual, value=1)
                    p = tuple(binding.parameters[i] for i in range(PARAMETERS))
                    for _ in range_(p[0]):
                        xp.reset(); yp.reset(); cp.reset()
                        emit_dw(xp, yp, cp, dw["zero_dw_f32"], dw["dw_window"], scratch, p[1])
                    for _ in range_(p[2]):
                        sp.reset(); op.reset()
                        emit_adam(sp, op, ad["adam_chunk"], ad["adam_params"], params, p[3])
                    sp.reset(); op.reset()
                    emit_pack(sp, op, ad["pack_half"], p[4], p[5])
    return array, kernels


def chunk_offset(chunk, rs, bs):
    """Element offset of a 64-channel chunk in direct rows: chunks fill a row of
    rs channels; with bs > 0 the rows are 128-channel blocks bs elements apart
    (a stage output wider than one block)."""
    at = chunk * K_STEP
    return (at // rs) * bs + at % rs if bs else at


def dw_sequence(array, dma, x, d, cc, *, groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs, d_rs, s2, g_state,
                x_elems, d_elems, c_elems, x_bs=0, d_bs=0, core_layout=None, memory_layout=None):
    from aie.dialects.aie import DMAChannelDir as D

    steps = groups * SPG
    nch = chunks // 4 if s2 else chunks
    output_depth(array, 1)
    start_dispatch(array, lambda column, row: (int(column < DW_COLS), steps, 0, 0, 0, 0))
    # A dW pass can read thousands of steps: its input side runs as standing rings
    # (two slots: a ring pass is two steps), one queue entry per group.
    cd = core_layout if core_layout is not None else CORE_PLAN.stage("dw")
    md = memory_layout if memory_layout is not None else MEMORY_PLAN.stage("dw")
    rings, upstream = [], []
    for column in range(DW_COLS):
        rings += _dw_rings(dma, array, column, cd, md)
        upstream += core_outputs(dma, array.cores[column], cd, 1) + memory_outputs(dma, array.memory[column], md, 1)
    dma.start(*upstream)

    def x_frame(column, g):
        if s2:
            phase, dy = dw_layout.S2_COLS[column]
            chunk = phase * (chunks // 4) + ci_pass
        else:
            chunk, dy = 2 * ci_pass + column // 3, column % 3
            chunk = chunk if chunk < chunks else 0
        rs = x_rs or K_STEP
        base = ((g * GROUP_OUT_ROWS + dy * wp) * x_rs + chunk_offset(chunk, x_rs, x_bs) if x_rs else
                (g * chunks + chunk) * GROUP_ROWS * K_STEP + dy * wp * K_STEP)
        return frame(x, SPG * WIN * K_STEP, base, dims=((SPG, STEP * rs), (WIN, rs), (K_STEP, 1)))

    def d_frame(g):
        first = 2 * co_pass
        rs = d_rs or K_STEP
        # A missing second chunk is read one row later instead: its rows are
        # discarded, and a zero stride would wrap in the hardware encoding.
        stride = K_STEP if first + 1 >= cochunks else (
            chunk_offset(first + 1, d_rs, d_bs) - chunk_offset(first, d_rs, d_bs) if d_rs else GROUP_ROWS * K_STEP)
        base = ((g * GROUP_OUT_ROWS + wp + 1) * d_rs + chunk_offset(first, d_rs, d_bs) if d_rs else
                ((g * cochunks + first) * GROUP_ROWS + wp + 1) * K_STEP)
        return frame(d, 2 * STEP * K_STEP, base, dims=((SPG, STEP * rs), (2, stride), (STEP, rs), (K_STEP, 1)))

    # Two groups in flight per shim input channel (queue depth 4). A finished
    # shim read of step j proves the core and memory-tile inputs finished
    # step j - MARGIN: data waits only in their two-slot rings and one frame
    # in transit. Ring entries of older groups then leave the queues.
    margin, passes = 5, SPG // 2
    in_flight = []
    for g in range(groups):
        if len(in_flight) == 2:
            dma.retire_sources(in_flight.pop(0))
            proven = max((g - 1) * SPG - margin, 0) // 2
            for ring in rings:
                dma.ring_progress(ring, proven)
        for ring in rings:
            dma.queue_ring(ring, passes)
        tasks = []
        for column in range(DW_COLS):
            tasks.append(dma.configure(array.shims[column], D.MM2S, 0, [x_frame(column, g)], issue_token=True))
            tasks.append(dma.configure(array.shims[column], D.MM2S, 1, [d_frame(g)], repeat_count=SPG - 1,
                                       issue_token=True))
        dma.start(*tasks)
        in_flight.append(tasks)
    for tasks in in_flight:
        dma.retire_sources(tasks)

    drains = []
    if g_state and s2:
        real = cochunks // 2 * nch * 72
        for wave in range(3):  # (row, dx) blocks 4 wave .. 4 wave + 3 of every column
            wave_drains = []
            for column in range(DW_COLS):
                phase, dy = dw_layout.S2_COLS[column]
                ky = 2 * dy - 1 + phase // 2
                for i in range(4 * wave, 4 * wave + 4):
                    r, dx = divmod(i, 3)
                    kx = 2 * dx - 1 + phase % 2
                    first = ((co_pass * nch + ci_pass) * 9 + 3 * ky + kx) * 8 + 2 * r if 0 <= kx < 3 else real
                    wave_drains.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                        cc, 2048, first * STATE_CHUNK, dims=((2, STATE_CHUNK), (2, 512), (512, 1)))], issue_token=True))
            dma.start(*wave_drains)
            if wave < 2:
                dma.retire_drained(wave_drains, wave_drains)
            drains = wave_drains
    else:
        for column in range(DW_COLS):
            if g_state:
                ch, dy = 2 * ci_pass + column // 3, column % 3
                first = ((co_pass * chunks + ch) * 9 + 3 * dy) * 8
                for r in range(4):
                    # A row's [dx][half][1024] to chunks 8 apart (dx) and 1 apart
                    # (half); 1024 as 2 x 512: a dimension holds < 1024 words.
                    drains.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                        cc, 2 * 2 * 512, (first + 2 * r) * STATE_CHUNK,
                        dims=((3, 8 * STATE_CHUNK), (2, STATE_CHUNK), (2, 512), (512, 1)))],
                        repeat_count=2, issue_token=True))
            else:
                drains.append(dma.configure(array.shims[column], D.S2MM, 0,
                                            [frame(cc, 4 * ACC, column * 4 * ACC)], issue_token=True))
        dma.start(*drains)
    dma.retire_drained(upstream + rings + drains, drains)


def _dw_rings(dma, array, column, cd, md):
    """A dW column's input rings: X and the row's dY slice into each core,
    the memory tile's X and dY fills and its broadcast-then-slices send."""
    return input_rings(dma, array.cores[column], array.memory[column], md, split=False, input_dims=X_CORE_DIMS,
                       second_dims=D_CORE_DIMS, second_slices=dy_slice, core_layout=cd)


def adam_sequence(array, dma, s, p, o, f, d, *, chunks, cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2,
                  s_elems, p_elems, scratch, core_layout=None, memory_layout=None):
    from aie.dialects.aie import DMAChannelDir as D

    rounds = chunks // CORES
    plan = adam_layout.pack_rows(cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    groups = {kind: [plan[kind][c::8] for c in range(8)] for kind in ("fwd", "dx")}
    col_steps = {kind: [sum(2 * g["nt"] for g in groups[kind][c]) for c in range(8)] for kind in groups}
    output_depth(array, 2)
    start_dispatch(array, lambda column, row: (0, 0, 1, rounds, col_steps["fwd"][column], col_steps["dx"][column]))
    cs = core_layout if core_layout is not None else CORE_PLAN.stage("state")
    ms = memory_layout if memory_layout is not None else MEMORY_PLAN.stage("state")

    # Adam: each core's first object is the step's scalars, then its rounds.
    upstream, sources, drains = [], [], []
    for column in range(8):
        upstream += core_transfers(dma, array.cores[column], cs, rounds + 1, rounds)
        upstream += memory_transfers(dma, array.memory[column], ms, rounds + 1, rounds, split=True)
    dma.start(*upstream)
    for column in range(8):
        sources.append(dma.configure(array.shims[column], D.MM2S, 0, [frame(p, 4 * IN_OBJ)]))
    dma.start(*sources)
    # At most two round blocks in flight per shim channel (queue depth 4).
    blocks = []
    for r0 in range(0, rounds, MAX_ITER):
        nr = min(MAX_ITER, rounds - r0)
        if len(blocks) == 2:
            dma.retire_drained(*blocks.pop(0))
        tasks = []
        for column in range(8):
            base = (r0 * CORES + column * 4) * IN_OBJ
            tasks.append(dma.configure(array.shims[column], D.MM2S, 0, [frame(
                s, nr * 4 * IN_OBJ, base, dims=((nr, CORES * IN_OBJ), (4 * IN_OBJ // CHUNK, CHUNK), (CHUNK, 1)))]))
            tasks.append(dma.configure(array.shims[column], D.S2MM, 0, [frame(
                o, 4 * OUT_OBJ, base + 2 * CHUNK,
                dims=((nr, CORES * IN_OBJ), (4, IN_OBJ), (OUT_OBJ // CHUNK, CHUNK), (CHUNK, 1)))],
                repeat_count=nr - 1, issue_token=True))
        dma.start(*tasks)
        blocks.append((tasks, tasks[1::2]))
    # A drained output proves its round's input was read and its chains ran.
    last_tasks, last_drains = blocks.pop()
    for block in blocks:
        dma.retire_drained(*block)
    dma.retire_drained(upstream + sources + last_tasks, last_drains)

    # Packs: per step, each row's half object goes straight to its slot in F
    # or D (a padded row to scratch). The core sends only the 4608 used bytes.
    # TODO: one fill per column for rows with affine chunks would keep two
    # steps in flight (the old staging path did); measure before adding it.
    P0 = 2 * CHUNK
    for kind, target in (("fwd", f), ("dx", d)):
        columns = [c for c in range(8) if col_steps[kind][c]]
        if not columns:
            continue
        upstream = []
        for column in columns:
            upstream += core_transfers(dma, array.cores[column], cs, col_steps[kind][column], col_steps[kind][column],
                                       output_bytes=HALF)
            upstream += memory_transfers(dma, array.memory[column], ms, col_steps[kind][column],
                                         col_steps[kind][column], split=True, output_bytes=HALF)
        dma.start(*upstream)
        steps = []
        for gi in range(max(len(groups[kind][c]) for c in columns)):
            active = [c for c in columns if gi < len(groups[kind][c])]
            nt = groups[kind][active[0]][gi]["nt"]  # one scheme per kind
            steps += [(gi, active, h, j) for h in range(2) for j in range(nt)]
        for index, (gi, active, h, j) in enumerate(steps):
            tasks, step_drains = [], []
            for column in active:
                grp = groups[kind][column][gi]
                for b, _ in grp["rows"]:
                    start = 0 if b is None else (b + grp["offs"][h][j]) * IN_OBJ
                    tasks.append(dma.configure(array.shims[column], D.MM2S, 0, [frame(
                        s, 5 * CHUNK, start + P0, dims=((5, IN_OBJ), (CHUNK, 1)))]))
                writes = [frame(target, HALF, addr + h * HALF + j * OBJ) if b is not None
                          else frame(p, HALF // 2, scratch) for b, addr in grp["rows"]]
                drain = dma.configure(array.shims[column], D.S2MM, 0, writes, issue_token=True)
                tasks.append(drain)
                step_drains.append(drain)
            dma.start(*tasks)
            # One step in flight: four row fills fill a shim queue. The last
            # step's drains also prove the stage's core and memory-tile chains.
            if index + 1 < len(steps):
                dma.retire_drained(tasks, step_drains)
            else:
                dma.retire_drained(upstream + tasks, step_drains)


class RawProgram:
    """A raw-dialect program with the interface `program_build` expects.

    The image and every stream regenerate the same core code; only the runtime
    sequence differs, so a stream-only lowering matches its image.
    """
    aiecc_flags = ["--alloc-scheme=basic-sequential"]

    def __init__(self, sequence, argument_types):
        self._sequence, self._argument_types = sequence, argument_types

    @property
    def compilable(self):
        return self

    def _generate(self, compile_into=None):
        from aie.dialects.aie import AIEDevice, device
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from aie.utils.compile.utils import compile_external_kernel

        kernels = []
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                array, used = emit_image()
                kernels.extend(used)
                dma = ProgramDma()

                @runtime_sequence(*self._argument_types)
                def sequence(*arguments):
                    self._sequence(array, dma, *arguments)
            ctx.module.operation.verify()
            if compile_into is not None:
                compile_into.mkdir(parents=True, exist_ok=True)
                for kernel in kernels:
                    compile_external_kernel(kernel, str(compile_into), "aie2p")
            return str(ctx.module)

    def generate_mlir(self):
        return self._generate()

    def compile(self, xclbin_path, inst_path):
        from aie.utils.compile.utils import compile_mlir_module

        work = Path(xclbin_path).with_suffix(".prj")
        module = self._generate(work)
        compile_mlir_module(module, insts_path=inst_path, xclbin_path=xclbin_path, work_dir=str(work),
                            options=self.aiecc_flags)


def direct_tail(wp):
    """Rows a direct dW operand keeps after its last 2048-row group: the last
    step's windows start 2 wp rows in and span STEP + 2 rows (dw_stream.h
    direct_tail)."""
    return max(GROUP_ROWS - GROUP_OUT_ROWS, 2 * wp + 2) + STEP


def dw_program(groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs=0, d_rs=0, s2=0, g_state=0, x_bs=0, d_bs=0):
    # A packed operand holds GROUP_ROWS rows per group (3 window rows of at
    # most 66). Direct rows have no such bound: the kernel reads windows at
    # dy * wp, so only the tail past the last group grows with wp.
    assert wp >= 3 and groups >= 1
    assert (x_rs and d_rs) or wp <= (GROUP_ROWS - GROUP_OUT_ROWS - 2) // 2, "packed dW operands: wp <= 66"
    assert not g_state or (chunks % (8 if s2 else 2) == 0 and cochunks % 2 == 0)
    tail = direct_tail(wp)  # rows a direct operand keeps after its last group
    assert (not x_bs or (x_rs and x_bs >= (groups * GROUP_OUT_ROWS + tail) * x_rs)) and \
        (not d_bs or (d_rs and d_bs >= (groups * GROUP_OUT_ROWS + tail) * d_rs))
    # Direct rows: the last chunk's block start plus one block's read extent.
    last_block = lambda n, rs, bs: (n - 1) * K_STEP // rs * bs if bs else 0
    x_elems = (last_block(chunks, x_rs, x_bs) + (groups * GROUP_OUT_ROWS + tail) * x_rs if x_rs else
               groups * chunks * GROUP_ROWS * K_STEP)
    d_elems = (last_block(cochunks, d_rs, d_bs) + (groups * GROUP_OUT_ROWS + tail) * d_rs if d_rs else
               groups * cochunks * GROUP_ROWS * K_STEP)
    nch = chunks // 4 if s2 else chunks
    c_elems = dw_layout.state_chunks(64 * nch, 64 * cochunks) * STATE_CHUNK if g_state else DW_COLS * 4 * ACC
    options = dict(groups=groups, wp=wp, chunks=chunks, cochunks=cochunks, ci_pass=ci_pass, co_pass=co_pass,
                   x_rs=x_rs, d_rs=d_rs, s2=s2, g_state=g_state, x_elems=x_elems, d_elems=d_elems, c_elems=c_elems,
                   x_bs=x_bs, d_bs=d_bs)
    key = "dw_" + dw_layout.stream_key(groups, wp, chunks, cochunks, ci_pass, co_pass, x_rs, d_rs, s2, g_state,
                                       x_bs, d_bs)
    types = (array_type(x_elems, bfloat16), array_type(d_elems, bfloat16), array_type(c_elems, np.float32))
    return key, RawProgram(lambda array, dma, x, d, c: dw_sequence(array, dma, x, d, c, **options), types)


# A flat arena (cin = cout = 0): the Adam stage only, for parameters without
# a packed weight layout (biases, norms, other kernel shapes). F and D are
# never written; XRT still wants real buffers, so they get placeholder bytes
# (adam_layout.h kFlatPlaceholder).
FLAT_PLACEHOLDER = 64


def adam_program(chunks, cin, cout, f_obs, d_obs, d_slot=adam_layout.SLOT, f_s2=0, d_s2=0):
    assert chunks % CORES == 0 and cin % 128 == 0 and cout % 128 == 0 and (cin > 0) == (cout > 0)
    assert d_slot in (9, adam_layout.SLOT) and f_s2 in (0, 1, 3, 5, 7) and d_s2 >= 0
    f_need = adam_layout.s2_fwd_slots(cin // 64, f_s2)[1] if f_s2 else adam_layout.SLOT * cin // 64
    d_need = adam_layout.s2_dx_slots(cout // 64, d_s2 - 1)[1] if d_s2 else d_slot * cout // 64
    assert chunks >= adam_layout.state_chunks(cin, cout) and f_obs >= f_need and d_obs >= d_need
    plan = adam_layout.pack_rows(cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    steps = max((sum(2 * g["nt"] for g in plan[kind][c::8]) for kind in ("fwd", "dx") for c in range(8)), default=0)
    # P keeps the old staging size, which the backend allocates: the scalars,
    # then a padded row's discarded half objects.
    s_elems, p_elems = chunks * IN_OBJ, 4 * IN_OBJ + 8 * steps * 4 * OUT_OBJ
    assert not steps or p_elems >= 4 * IN_OBJ + HALF // 2
    options = dict(chunks=chunks, cin=cin, cout=cout, f_obs=f_obs, d_obs=d_obs, d_slot=d_slot, f_s2=f_s2, d_s2=d_s2,
                   s_elems=s_elems, p_elems=p_elems, scratch=4 * IN_OBJ)
    key = "adam_" + adam_layout.stream_key(chunks, cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    types = (array_type(s_elems, bfloat16), array_type(p_elems, bfloat16), array_type(s_elems, bfloat16),
             array_type(max(plan["F"], FLAT_PLACEHOLDER), np.uint8), array_type(max(plan["D"], FLAT_PLACEHOLDER), np.uint8))
    return key, RawProgram(lambda array, dma, s, p, o, f, d: adam_sequence(array, dma, s, p, o, f, d, **options),
                           types)


def build(out_dir, kind, keep_prj=False, **options):
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device

    set_current_device(from_name("npu2", n_cols=None))
    key, design = (dw_program if kind == "dw" else adam_program)(**options)
    return build_stream(design, Path(out_dir), key, IMAGE, keep_prj=keep_prj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-prj", action="store_true")
    kinds = ap.add_subparsers(dest="kind", required=True)
    dw = kinds.add_parser("dw")
    for name in ("groups", "wp", "chunks", "cochunks", "ci-pass", "co-pass"):
        dw.add_argument(f"--{name}", type=int, required=True)
    for name in ("x-rs", "d-rs", "s2", "g-state", "x-bs", "d-bs"):
        dw.add_argument(f"--{name}", type=int, default=0)
    ad = kinds.add_parser("adam")
    for name in ("chunks", "cin", "cout", "f-obs", "d-obs"):
        ad.add_argument(f"--{name}", type=int, required=True)
    ad.add_argument("--d-slot", type=int, default=adam_layout.SLOT)
    ad.add_argument("--f-s2", type=int, default=0)
    ad.add_argument("--d-s2", type=int, default=0)
    a = vars(ap.parse_args())
    out, kind, keep = a.pop("out"), a.pop("kind"), a.pop("keep_prj")
    print(build(out, kind, keep, **a))


if __name__ == "__main__":
    main()
