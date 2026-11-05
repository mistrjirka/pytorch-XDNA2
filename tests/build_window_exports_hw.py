"""Production window export streams on one catalogue image.

Build with the managed IRON Python. Every stream comes from the real
program_streams / window_stream path, not fixture DMA. Each export stream
carries three exports (Copy, tanh, clamp). The plain stream of the same
producer, on the same image, gives the raw oracle for the Copy export.
"""
from pathlib import Path
import argparse, json, sys

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo), str(repo / 'xdna_train/_designs')]
import numpy as np
from program_catalogue import ProgramRequest
from program_streams import build_catalogue_stream, create_program_stream
import conv3x3w as cw

REQUEST = {"schema": 1, "target": "npu2", "profile": "broadcast_split_one_hot_v1",
           "engines": [{"engine": "window", "engines": ["conv", "sum", "materialize"], "fragments": ["tanh", "clamp"]}]}
# (stream options, tile shape for the packet, valid channels, export specs).
# Specs: (mode, first, count); modes 0 Copy, 1 tanh, 3 clamp.
CASES = {
    "conv": (dict(groups=2, wp=18, chunks=1, in_cin=64), [128, 2048, 0, 1, 1], 128,
             [(0, 0, 128), (1, 61, 40), (3, 5, 100)]),
    # A 1x1 conv: the centre tap only (tap class 1), lab04's output head.
    "conv1x1": (dict(groups=2, wp=18, chunks=1, in_cin=64, classes="0,1,0,0,0"), [128, 2048, 0, 1, 1], 128,
                [(0, 0, 128), (1, 61, 40), (3, 5, 100)]),
    "narrow": (dict(groups=2, wp=18, chunks=1, in_cin=64, narrow=1), [64, 4096, 2048, 1, 1], 64,
               [(0, 0, 64), (1, 3, 50), (3, 0, 64)]),
    "sum": (dict(groups=1, wp=18, chunks=1, add=2, srcs="1:64,1:64"), [64, 4096, 64, 2, 1], 64,
            [(0, 0, 64), (1, 10, 30), (3, 1, 60)]),
    # A sum whose sources go through their prologue (the combine stages'
    # path): per iteration the sources' objects, then the packet.
    "sum_prologue": (dict(groups=1, wp=18, chunks=1, add=2, srcs="1:64,1:64", prologue=1), [64, 4096, 64, 2, 1], 64,
                     [(0, 0, 64), (1, 10, 30), (3, 1, 60)]),
    # Materialize without a prologue: the standalone unary stage. No raw stream.
    "copy": (dict(groups=2, wp=18, chunks=1, in_cin=64, mat=1), [128, 2048, 0, 1, 1], 64,
             [(0, 0, 64), (1, 0, 64), (3, 7, 20)]),
}
ENGINES, PROGRAM = "conv+sum+materialize", "tanh+clamp"
# --prologue-sums: the sums alone on an image with the prologue fragment (the
# conv image with it exceeds the code limit).
PROLOGUE_SUMS = ("sum", "sum_prologue")
C_REGION = 1 << 27


def drains(options):
    """Every C drain of the stream as (region, offset in region, sizes, strides)."""
    schedule = cw.stream_schedule(**options, engines=ENGINES, program=PROGRAM)
    taps = []
    for op in schedule.ops:
        if op.kind == "drain" and op.fifo[0] == "C":
            offset = int(op.tap.offset)
            taps.append((offset // C_REGION, offset % C_REGION, list(map(int, op.tap.sizes)), list(map(int, op.tap.strides))))
    return taps


def extents(options):
    """Elements each (argument, 256 MiB region) needs, from every fill and drain."""
    schedule = cw.stream_schedule(**options, engines=ENGINES, program=PROGRAM)
    unit = {"x": 1 << 27, "c": 1 << 27, "xe": 1 << 27, "s": 1 << 27, "b": (1 << 28) // 9}
    result = {}
    for op in schedule.ops:
        if op.kind not in ("fill", "drain"):
            continue
        pieces = [(op._rt_data, op.tap)]
        if op.chain is not None:
            pieces = [(data, tap) for data, tap in op.chain.parts] if op.chain.parts else \
                [(op._rt_data, tap) for tap in op.chain.taps]
        for data, tap in pieces:
            first = int(tap.offset)
            last = first + sum((int(n) - 1) * int(st) for n, st in zip(tap.sizes, tap.strides))
            region = first // unit[data]
            assert last // unit[data] == region, "a transfer crosses a region"
            key = f"{data}{region}"
            result[key] = max(result.get(key, 0), last % unit[data] + 1)
    return result


def sizes(options):
    stream = create_program_stream(ProgramRequest.from_dict(REQUEST), "conv3x3w", options)
    return [int(np.prod(t.__args__[0])) for t in stream.argument_types]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prologue-sums", action="store_true")
    args = parser.parse_args()
    global ENGINES, PROGRAM
    if args.prologue_sums:
        ENGINES, PROGRAM = "sum", "prologue+reduce+tanh+clamp"
        REQUEST["engines"][0].update(engines=["sum"], fragments=["prologue", "reduce", "tanh", "clamp"])
    request = ProgramRequest.from_dict(REQUEST)
    records, directory = [], None
    for name, (options, shape, channels, specs) in CASES.items():
        if (name in PROLOGUE_SUMS) != args.prologue_sums and name != "sum":
            continue
        variants = [("export", dict(options, exports=len(specs), tanh=1, clamp=1))]
        if name != "copy":
            variants.insert(0, ("raw", dict(options)))
        if name == "sum_prologue":
            # Statistics of the sum (a loss reduction): per-channel sums into S.
            variants.append(("stats", dict(options, stats=1)))
        for variant, stream in variants:
            folder, key, _ = build_catalogue_stream(args.root, request, "conv3x3w", stream)
            assert directory in (None, folder), "every stream must share one image"
            directory = folder
            records.append({"case": name, "variant": variant, "key": key, "options": stream, "shape": shape,
                            "channels": channels, "specs": specs if variant == "export" else [],
                            "arguments": sizes(stream), "drains": drains(stream), "extents": extents(stream)})
            print("STREAM", name, variant, key, flush=True)
    (Path(directory) / "cases.json").write_text(json.dumps(records, indent=1))
    print("WINDOW EXPORT STREAMS READY", directory, flush=True)


if __name__ == "__main__":
    main()
