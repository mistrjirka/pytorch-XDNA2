#!/usr/bin/env python3
"""DMA pixel fold: exact pixel-major rows, including partial channel blocks."""
import argparse
import json
from pathlib import Path

import torch
import xdna_train
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS

parser = argparse.ArgumentParser()
parser.add_argument("--prepare-only", action="store_true")
parser.add_argument("--capture-only", action="store_true")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
xdna_train.register_xdna_device()
C = xdna_train.device._C
cases = [(4, 64, 2, 3), (8, 128, 4, 4), (4, 192, 2, 3), (16, 256, 2, 2), (16, 512, 2, 2), (16, 448, 2, 2)]

if args.prepare_only:
    for batch, channels, height, width in cases:
        stride = 64 if channels <= 64 else (channels + 127) // 128 * 128
        streams = []
        for chunks,count in ((2,channels//128),(1,int(channels%128!=0))):
            if not count: continue
            out_stride = channels * height * width
            suffix=f'_R{count}' if count>1 else ''
            replay=f' --block-replay {count}' if count>1 else ''
            streams.append({"family": "conv3x3w",
                            "key": f"g{batch}_w{width+2}_c{chunks}_i{stride}_o{out_stride}_h{height}{suffix}",
                            "arguments": f"--groups {batch} --wp {width+2} --chunks {chunks} --in-cin {stride} --out-rs {out_stride} --fold {height}{replay}",
                            "selectors": {**dict.fromkeys(WINDOW_STREAM_FIELDS, 0), "fold": height}})
        ready = C.compile_program_streams(streams)
        assert ready["status"] == "ready", ready
    print("ACTUAL FOLD KEYS READY", flush=True)
else:
    graphs = []
    for shape in cases:
        batch, channels, height, width = shape
        # Integer payloads expose accidental arithmetic on NaNs or signed zeros.
        count = batch * channels * height * width
        cpu = (torch.arange(count, dtype=torch.int64) * 131 % 65536).to(torch.int16).view(torch.bfloat16).reshape(shape)
        reference = cpu.permute(0, 2, 3, 1).contiguous().reshape(batch, -1, 1, 1)
        xdna_train.set_npu_mode(0)
        value = cpu.to("xdna")
        with xdna_train.lazy_graph_capture() as graph:
            folded = torch.ops.xdna._fold_pixels(value)
            folded.cpu()
        plan = C.plan_step_graph(graph)
        placements = [(op, where) for _, op, where in plan["placement"] if op == "xdna::_fold_pixels."]
        assert placements and all(not where.startswith("host") for _, where in placements), plan
        graphs.append({"shape": shape, "graph": graph, "plan": plan})
        assert torch.equal(folded.cpu().view(torch.int16), reference.view(torch.int16))
        if args.capture_only:
            print(f"{shape}: metadata/CPU reference OK", flush=True)
            continue
        xdna_train.set_npu_mode(2)
        for step in range(2):
            C.record_program_streams(True)
            try:
                folded = torch.ops.xdna._fold_pixels(value)
                result = folded.cpu()
            finally:
                records = C.record_program_streams(False)
            streams = [s for record in records for s in record["streams"]]
            folds = [s for s in streams if s.get("selectors", {}).get("fold") == height]
            full,tail=divmod(channels,128)
            assert len(folds) == bool(full)+bool(tail), (shape, records)
            if full>1: assert folds[0]['key'].endswith(f'_R{full}'), (shape,folds)
            assert torch.equal(result.view(torch.int16), reference.view(torch.int16)), (shape, step)
        print(f"{shape}: NPU fold bit-exact, two replays", flush=True)
    if args.output:
        args.output.write_text(json.dumps(graphs))
    print("ALL OK", flush=True)
