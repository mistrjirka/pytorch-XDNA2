"""Build real engine compositions through the generic program constructor."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from ml_dtypes import bfloat16

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "xdna_train/_designs")]
import conv3x3w as cw
import weight_update as wu
from shared_engines import dw_engine, optimizer_engine, window_engine
from shared_program import build_program_stream
from window_stream import BufferTarget, WindowBuffers, WindowPlacement, create_window_stream

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
ap.add_argument("window_cache", type=Path)
ap.add_argument("--optimizer", action="store_true")
ap.add_argument("--catalogue", action="store_true")
ap.add_argument("--window-engines", default="")
ap.add_argument("--window-program", default="base")
args = ap.parse_args()
key = "g1_w18_c2_i128"
reference = json.loads((args.window_cache / f"{key}.layout.json").read_text())
selection = cw.select_window_program(args.window_engines, args.window_program)
engines = (window_engine(selection, program=args.window_program), dw_engine())
if args.optimizer:
    engines += (optimizer_engine(),)
options = dict(groups=1, wp=18, chunks=2, cochunks=2, ci_pass=0, co_pass=0, x_rs=128, d_rs=128, s2=0, g_state=0)
_, dw = wu.dw_program(**options)
sizes = [int(t.__args__[0][0]) for t in dw._argument_types]
options.update(x_elems=sizes[0], d_elems=sizes[1], c_elems=sizes[2])
margin = (options["wp"] + 1) * options["d_rs"]
base = create_window_stream(groups=1, wp=18, chunks=2, in_cin=128,
                            engines=args.window_engines, program=args.window_program)
types = (np.ndarray[(max(sizes[0], reference["bytes"][0] // 2),), np.dtype[bfloat16]], base.argument_types[1],
         np.ndarray[(max(sizes[1], reference["bytes"][2] // 2 + margin),), np.dtype[bfloat16]],
         dw._argument_types[2], base.argument_types[4])

state_chunks = wu.adam_layout.state_chunks(128, 128)
_, adam = wu.adam_program(state_chunks, 128, 128, 21, 21)
_, gstate = wu.dw_program(**{**{k: v for k, v in options.items() if k not in ("x_elems", "d_elems", "c_elems")}, "g_state": 1})
gstate_types = (*types[:3], gstate._argument_types[2], types[4])
adam_types = (*adam._argument_types[:4], np.ndarray[((1 << 28) + 128,), np.dtype[np.uint8]])


request = None
catalogue_streams = {}
if args.catalogue:
    from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest
    from program_streams import build_catalogue_image, build_catalogue_stream
    if selection is None:
        raise ValueError("catalogue requests use explicit window engines")
    request = ProgramRequest((WindowRequest(selection), DwRequest(), *((OptimizerRequest(),) if args.optimizer else ())))
    root = args.output
    previous_streams = set(root.glob("*/*/*.bin"))
    image_directory, image_placement = build_catalogue_image(root, request, keep_prj=True)
    assert set(root.glob("*/*/*.bin")) == previous_streams, "image build unexpectedly published a seed stream"
    stream_options = {k: v for k, v in options.items() if k not in ("x_elems", "d_elems", "c_elems")}
    families = [("conv3x3w", {"groups": 1, "wp": 18, "chunks": 2, "in_cin": 128}),
                ("conv3x3w_dw", dict(stream_options, g_state=1))]
    if args.optimizer:
        families.append(("adam", dict(chunks=state_chunks, cin=128, cout=128, f_obs=21, d_obs=21)))
    for family, settings in families:
        directory, stream_key, stream_placement = build_catalogue_stream(root, request, family, settings, keep_prj=True)
        assert directory == image_directory and stream_placement.identity == image_placement.identity
        catalogue_streams[family] = stream_key
    args.output = directory
    root.mkdir(parents=True, exist_ok=True)
    (root / "program-location.txt").write_text(str(directory))


def emit(kind):
    def sequence(program, dma, x, b, y, gradient, markers):
        placement = program.placement
        descriptor = create_window_stream(placement=WindowPlacement(placement.core, placement.memory),
                                          groups=1, wp=18, chunks=2, in_cin=128,
                                          engines=args.window_engines, program=args.window_program)

        def window(origin=margin, select=True):
            if select:
                program.select_engine("window")
            buffers = WindowBuffers(BufferTarget(x), BufferTarget(b), BufferTarget(y, origin),
                                    BufferTarget(gradient), BufferTarget(markers))
            descriptor.emit(program.array, dma, program.completed, buffers,
                            complete=lambda tasks: program.complete_stage("window", dma, markers, 1 << 27,
                                                                          element_bytes=2, upstream=tasks))

        def gradient_stage(g_state=False):
            program.select_engine("dw")
            current = {**options, "g_state": int(g_state)}
            if g_state:
                current["c_elems"] = int(gstate._argument_types[2].__args__[0][0])
            wu.dw_sequence(program.array, dma, x, y, gradient, **current,
                           core_layout=placement.core.stage("dw"), memory_layout=placement.memory.stage("dw"))
            program.complete_stage("dw", dma, markers, 1 << 27, element_bytes=2)

        if kind == "window-prefix":
            program.select_engine("window")
        elif kind == "window-reference":
            window(0, False)
        elif kind == "dw":
            gradient_stage()
        elif kind == "window-dw":
            window()
            gradient_stage()
        elif kind == "dw-window":
            gradient_stage()
            window()
        elif kind == "window-dw-gstate":
            window()
            gradient_stage(True)
        else:
            raise ValueError(kind)
    return sequence


for kind in ("dw", "window-prefix", "window-reference", "window-dw", "dw-window"):
    placement = build_program_stream(args.output, engines, types, emit(kind), kind, keep_prj=True, contract=request.stream_contract if request else None)

if args.optimizer:
    build_program_stream(args.output, engines, gstate_types, emit("window-dw-gstate"), "window-dw-gstate", keep_prj=True, contract=request.stream_contract if request else None)

    def optimizer(program, dma, s, p, o, f, d):
        program.select_engine("state")
        wu.adam_sequence(program.array, dma, s, p, o, f, d,
                         chunks=state_chunks, cin=128, cout=128, f_obs=21, d_obs=21,
                         d_slot=wu.adam_layout.SLOT, f_s2=0, d_s2=0,
                         s_elems=int(adam._argument_types[0].__args__[0][0]),
                         p_elems=int(adam._argument_types[1].__args__[0][0]), scratch=4 * wu.IN_OBJ,
                         core_layout=program.placement.core.stage("state"), memory_layout=program.placement.memory.stage("state"))
        program.complete_stage("state", dma, d, 1 << 28, element_bytes=1)

    build_program_stream(args.output, engines, adam_types, optimizer, "optimizer", keep_prj=True, contract=request.stream_contract if request else None)
(args.output / "layout.json").write_text(json.dumps({
    "window": reference, "dw_elements": sizes, "groups": 1, "wp": 18, "row_stride": 128,
    "selector": placement.selector, "static_identity": placement.identity, "catalogue_streams": catalogue_streams,
    "core_arena": [placement.core.arena_offset, placement.core.arena_bytes],
    "optimizer": None if not args.optimizer else {
        "chunks": state_chunks,
        "bytes": [int(np.prod(ty.__args__[0])) * np.dtype(ty.__args__[1].__args__[0]).itemsize for ty in adam._argument_types]}}, indent=2))
print("GENERIC PROGRAM BUILT", placement.identity)
