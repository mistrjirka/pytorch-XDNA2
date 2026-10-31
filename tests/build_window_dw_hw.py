"""Build a window/dW image with one checked data-path ABI and stage selector.

The window stream comes from its verified cache. Its layout must remain exact.
The generated dW stream reads that producer's canonical rows, then awaits all
32 worker tails. No tensor crosses the host between these stages.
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
import weight_update as wu
from arena_port import ArenaPort, frame_view
from broadcast_split_dataflow import create_broadcast_split_array, lock_value_address
from dma_program import ProgramDma
from dw_engine import declare_dw_kernels, emit_dw
from program_resources import write_code_resources
from stage_storage import StageStorage, StoragePlan, plan_stage_storage
from stage_barriers import worker_completion
from window_stage import EnteredDispatch, declare_window_stage, window_storage
from aie.dialects.aie import AIEDevice, DMAChannelDir, LockAction, WireBundle, core, device, flow, use_lock
from aie.dialects.aiex import npu_write32, runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module


def compose_storage():
    window, memory, persistent = window_storage()
    # The window reservation is a proposal, not dW's old 3-KiB reservation.
    # The linked resource check verifies both engines' actual call stacks.
    dw = StageStorage("dw", tuple(p.frame for p in wu.CORE_PLAN.stage("dw").frames), window.stack_bytes)
    dy = StageStorage("dw", tuple(p.frame for p in wu.MEMORY_PLAN.stage("dw").frames), 0)
    cores = plan_stage_storage((window, dw), persistent_bytes=persistent)
    tiles = plan_stage_storage((memory, dy), persistent_bytes=0, capacity_bytes=524288)
    reference = plan_stage_storage((window,), persistent_bytes=persistent)
    original_memory = plan_stage_storage((memory,), persistent_bytes=0, capacity_bytes=524288)
    if not isinstance(cores, StoragePlan) or not isinstance(tiles, StoragePlan):
        raise ValueError("window/dW storage overflow", cores, tiles)
    if (cores.arena_offset != reference.arena_offset or cores.stage("window") != reference.stage("window") or
            tiles.arena_offset != original_memory.arena_offset or tiles.stage("window") != original_memory.stage("window")):
        raise ValueError("the cached window stream's static layout changed")
    return cores, tiles


ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("window_cache", type=Path)
ap.add_argument("--program", default="base", help="window fragment set, including resource-rejection probes")
args = ap.parse_args()
KEY = "g1_w18_c2_i128"
layout = json.loads((args.window_cache / f"{KEY}.layout.json").read_text())
core_plan, memory_plan = compose_storage()
if layout["core_arena"] != [core_plan.arena_offset, core_plan.arena_bytes]:
    raise ValueError("window cache arena differs from the composed image")
# The window uses words 0..62 and does not write the spare word. The prefix
# explicitly selects window mode after dW. Check ownership, never shift its ABI.
TAG = cw.RTP_QCH + 1
if TAG != cw.RTP_LEN - 1:
    raise ValueError("window parameters no longer leave one selector word")
schedule = cw.stream_schedule(groups=1, wp=18, chunks=2, in_cin=128, program=args.program)
if any(TAG in dict(values) for values in schedule.params):
    raise ValueError("window stream already owns the proposed selector word")
COMPLETION = 1 << 27
options = dict(groups=1, wp=18, chunks=2, cochunks=2, ci_pass=0, co_pass=0, x_rs=128, d_rs=128, s2=0, g_state=0)
_, descriptor = wu.dw_program(**options)
x_type, d_type, g_type = descriptor._argument_types
sizes = [int(t.__args__[0][0]) for t in descriptor._argument_types]
types = (x_type, d_type, g_type, np.ndarray[(1,), np.dtype[bfloat16]],
         np.ndarray[(COMPLETION + 64,), np.dtype[bfloat16]])
options.update(x_elems=sizes[0], d_elems=sizes[1], c_elems=sizes[2])


def generate(kind, project=None):
    kernels = []
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def dev():
            array = create_broadcast_split_array(core_plan, memory_plan, input_depth=1, second_depth=2,
                                                 output_depth=1, parameter_count=cw.RTP_LEN)
            for col in cw.MERGE_COLS:
                flow(array.memory[col].tile, WireBundle.DMA, 3, array.shims[col], WireBundle.DMA, 1)
            window = declare_window_stage(schedule.kept, schedule.selection)
            dw = declare_dw_kernels(ROOT / "conv3x3w_dw_kernel.cc", {
                "x": np.ndarray[(wu.WIN, wu.K_STEP), np.dtype[bfloat16]],
                "dy": np.ndarray[(wu.STEP, wu.CO_ROW), np.dtype[bfloat16]],
                "acc": np.ndarray[(wu.ACC,), np.dtype[np.float32]],
                "scratch": np.ndarray[(4 * wu.STEP,), np.dtype[v8bfp16ebs8]]}, cw.default_aie_kernels(), wu.WIN)
            kernels.extend([*window.kernels.values(), *dw.values()])
            for kernel in dw.values():
                kernel.resolve()
            done = {}
            dw_layout = core_plan.stage("dw")
            for column in range(8):
                for row, binding in enumerate(array.cores[column]):
                    bound = window.bind(binding, core_plan, column, row)
                    done[column, row] = bound.done

                    @core(binding.tile, stack_size=core_plan.stack_bytes)
                    def body():
                        ie, iff, de, df, oe, of, ready = binding.locks
                        xp = ArenaPort(binding.arena, dw_layout.frame("in"), iff, ie, binding.cursors, 0)
                        yp = ArenaPort(binding.arena, dw_layout.frame("second"), df, de, binding.cursors, 1)
                        cp = ArenaPort(binding.arena, dw_layout.frame("out"), oe, of, binding.cursors, 2)
                        scratch = frame_view(binding.arena, dw_layout.frame("scratch"))
                        for _ in range_(0xFFFFFFFF):
                            use_lock(ready, LockAction.AcquireGreaterEqual, value=1)
                            tag = binding.parameters[TAG]
                            for _ in range_(1 - tag):
                                bound.emit(EnteredDispatch())
                            if column < wu.DW_COLS:
                                for _ in range_(tag):
                                    steps = binding.parameters[1]
                                    xp.reset(); yp.reset(); cp.reset()
                                    emit_dw(xp, yp, cp, dw["zero_dw_f32"], dw["dw_window"], scratch, steps)
                            use_lock(bound.done, LockAction.Release, value=1)
            dma = ProgramDma()

            @runtime_sequence(*types)
            def sequence(x, dy, gradient, unused, markers):
                window_mode = kind == "window-prefix"
                for column in range(8):
                    npu_write32(address=lock_value_address(column, 1, 0), value=4 if window_mode else 8)
                    for row, binding in enumerate(array.cores[column]):
                        binding.parameters[TAG] = int(not window_mode)
                        npu_write32(address=lock_value_address(column, row + 2, 0), value=1 if window_mode else 2)
                if not window_mode:
                    wu.dw_sequence(array, dma, x, dy, gradient, **options)
                    tasks, drains = worker_completion(dma, array, core_plan.stage("window"), memory_plan.stage("window"),
                                                       done, markers, COMPLETION, element_bytes=2)
                    dma.start(*tasks)
                    dma.retire_drained(tasks, drains)
        ctx.module.operation.verify()
        if project:
            for kernel in kernels:
                compile_external_kernel(kernel, str(project), "aie2p")
        return str(ctx.module)


out = args.output
out.mkdir(parents=True)
project = out / "project"
project.mkdir()
module = generate("dw", project)
(out / "generated.mlir").write_text(module)
compile_mlir_module(module, insts_path=str(out / "dw.bin"), xclbin_path=str(out / ".program.xclbin.tmp"),
                    work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
write_code_resources(project, out / "program.resources.json", "window-dw")
(out / ".program.xclbin.tmp").replace(out / "program.xclbin")
(out / "prefix").mkdir()
compile_mlir_module(generate("window-prefix"), insts_path=str(out / "window-prefix.bin"), work_dir=str(out / "prefix"),
                    options=["--no-compile", "--no-link", "--alloc-scheme=basic-sequential"])
(out / "window.bin").write_bytes((args.window_cache / f"{KEY}.bin").read_bytes())
(out / "layout.json").write_text(json.dumps({
    "window": layout, "dw_elements": sizes, "groups": 1, "wp": 18, "row_stride": 128,
    "selector": TAG, "core_arena": [core_plan.arena_offset, core_plan.arena_bytes]}, indent=2))
print("WINDOW/DW IMAGE BUILT", flush=True)
