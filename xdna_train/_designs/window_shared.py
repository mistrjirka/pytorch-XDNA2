"""Window engines on the broadcast/split profile.

Replay the compatibility builder's stream schedule using arena ports, standing
DMA rings and worker-tail completion barriers. Shapes are runtime data. Keep
this entry point separate until the complete cache and mixed-engine programs
are verified. It does not change production placement or program boundaries.
"""
from pathlib import Path
import fcntl
import inspect
import json
import shutil
import numpy as np

import conv3x3w as cw
from broadcast_split_dataflow import create_broadcast_split_array
from dma_program import ProgramDma
from program_resources import write_code_resources
from window_stage import PARAMETERS, declare_window_stage
from window_stream import BufferTarget, WindowBuffers, create_window_stream
from aie.dialects.aie import AIEDevice, LockAction, WireBundle, core, device, flow, use_lock
from aie.dialects.aiex import runtime_sequence, v8bfp16ebs8
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module


def build_shared_window(out, *, image="program.xclbin", key="program", keep_prj=True, **stream):
    descriptor = create_window_stream(**stream)
    stream, schedule = descriptor.options, descriptor.schedule
    core_plan, memory_plan = descriptor.placement.core, descriptor.placement.memory
    completion_binding = descriptor.completion
    windows, tiles, objects, copies = descriptor.frames
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    project = out / f".{key}.prj"
    project.mkdir(exist_ok=True)
    array, kernels, completed = None, None, {}
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def dev():
            nonlocal array, kernels
            array = create_broadcast_split_array(core_plan, memory_plan, input_depth=1, second_depth=2,
                                                 output_depth=1, parameter_count=PARAMETERS)
            # Keep this test-only until the full profile port is verified. It is
            # the unused memory-tile output channel, not another core route.
            for column in cw.MERGE_COLS:
                flow(array.memory[column].tile, WireBundle.DMA, 3, array.shims[column], WireBundle.DMA, 1)
            window = declare_window_stage(schedule.kept, schedule.selection)
            kernels = window.kernels
            nonlocal completed
            completed = {}
            for column in range(cw.COLS):
                for row, binding in enumerate(array.cores[column]):
                    bound = window.bind(binding, core_plan, column, row)
                    completed[column, row] = bound.done

                    @core(binding.tile, stack_size=core_plan.stack_bytes)
                    def body():
                        for _ in range_(0xFFFFFFFF):
                            bound.emit()
                            use_lock(bound.done, LockAction.Release, value=1)

            @runtime_sequence(*descriptor.argument_types)
            def sequence(x, b, c, xe, s):
                descriptor.emit(array, ProgramDma(), completed,
                                WindowBuffers(*(BufferTarget(data) for data in (x, b, c, xe, s))))
        ctx.module.operation.verify()
        if keep_prj:
            (project / "generated.mlir").write_text(str(ctx.module))
        image_path = out / image
        instruction_path = out / f".{key}.bin.tmp"
        report = image_path.with_suffix(".resources.json")
        with (out / f".{image}.lock").open("a") as image_lock:
            fcntl.flock(image_lock, fcntl.LOCK_EX)
            if not image_path.exists():
                for kernel in kernels.values():
                    compile_external_kernel(kernel, str(project), "aie2p")
                temporary = out / f".{image}.tmp"
                compile_mlir_module(ctx.module, insts_path=str(instruction_path), xclbin_path=str(temporary),
                                    work_dir=str(project), options=["--alloc-scheme=basic-sequential"])
                write_code_resources(project, report, image_path.stem, schedule.selection)
                resources = json.loads(report.read_text())
                resources["stream_contract"] = {"completion": completion_binding}
                contract_report = report.with_name(report.name + ".tmp")
                contract_report.write_text(json.dumps(resources, indent=2) + "\n")
                contract_report.replace(report)
                temporary.replace(image_path)
            else:
                if not report.is_file():
                    raise ValueError(f"{image_path}: missing resource report; use a fresh source cache")
                compile_mlir_module(ctx.module, insts_path=str(instruction_path), work_dir=str(project),
                                    options=["--no-compile", "--no-link", "--alloc-scheme=basic-sequential"])


    def nbytes(ty):
        shape, dtype = ty.__args__[0], ty.__args__[1].__args__[0]
        return int(np.prod(shape)) * (9 if dtype is v8bfp16ebs8 else np.dtype(dtype).itemsize)


    (out / ("layout.json" if key == "program" else f"{key}.layout.json")).write_text(json.dumps({
        "stream": stream,
        "key": cw.stream_key(*[stream[n] for n in inspect.signature(cw.stream_key).parameters])
        + ("__" + schedule.selection.identity if schedule.selection else ""),
        "compat_image": (f"conv3x3w-{schedule.selection.identity}.xclbin" if schedule.selection
                         else cw.xclbin_name(stream["program"])),
        "bytes": [nbytes(t) for t in (schedule.X_ty, schedule.B_ty, schedule.C_ty, schedule.Xe_ty, schedule.S_ty)],
        "completion": completion_binding,
        "windows": windows, "tiles": tiles, "objects": objects, "copies": copies,
        "core_arena": [core_plan.arena_offset, core_plan.arena_bytes]}, indent=2))
    # Existence is the runtime's ready signal. Publish only after lowering
    # and metadata succeed, never while the compiler is writing the stream.
    instruction_path.replace(out / f"{key}.bin")
    if not keep_prj:
        shutil.rmtree(project, ignore_errors=True)
    return key


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep-prj", action="store_true")
    for name, parameter in inspect.signature(cw.stream_schedule).parameters.items():
        ap.add_argument("--" + ("max" if name == "maxp" else name.replace("_", "-")),
                        dest=name, type=type(parameter.default), default=parameter.default)
    args = ap.parse_args()
    stream = {name: getattr(args, name) for name in inspect.signature(cw.stream_schedule).parameters}
    selection = cw.select_window_program(args.engines, args.program)
    key = cw.stream_key(*[stream[n] for n in inspect.signature(cw.stream_key).parameters])
    if selection:
        key += "__" + selection.identity
    image = f"conv3x3w-{selection.identity}.xclbin" if selection else cw.xclbin_name(args.program)
    print(build_shared_window(args.out, image=image, key=key, keep_prj=args.keep_prj, **stream))


if __name__ == "__main__":
    main()
