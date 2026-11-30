#!/usr/bin/env python3
"""Spatial means use fold, a constant 1x1 matrix and exact gradient broadcast."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys

os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"
import torch
import xdna_train
from xdna_train.device import _C
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_tolerance import within

parser = argparse.ArgumentParser()
parser.add_argument("--capture-only", type=Path)
parser.add_argument("--prepare-only", action="store_true")
parser.add_argument("--case", choices=("rect", "head128", "partial", "head512", "channels3", "channels65", "channels129"), action="append")
args = parser.parse_args()
xdna_train.register_xdna_device()
CASES = {"rect": (4, 64, 2, 3), "head128": (8, 128, 4, 4),
         "partial": (4, 192, 2, 3), "head512": (16, 512, 2, 2),
         "channels3": (4, 3, 2, 3), "channels65": (4, 65, 2, 3), "channels129": (4, 129, 2, 3)}
cases = [(name, shape) for name, shape in CASES.items() if not args.case or name in args.case]

if args.prepare_only:
    # Use the real key encoder without importing the IRON compiler into Torch.
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "xdna_train/_designs/conv3x3w.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stream_key")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "window_key", "exec"), scope)

    def stream(**values):
        key = scope["stream_key"](**values)
        selectors = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
        command = []
        rename = {"in_cin": "in-cin", "out_rs": "out-rs", "maxp": "max"}
        for field, value in values.items():
            command.extend(("--" + rename.get(field, field), str(value)))
            if field in selectors:
                selectors[field] = value
        return dict(family="conv3x3w", key=key, arguments=" ".join(command), selectors=selectors)

    for name, (batch, channels, height, width) in cases:
        padded = (channels + 63) // 64 * 64
        block = 64 if channels <= 64 else 128
        chunks = block // 64
        folded = padded * height * width
        full_sum = stream(groups=(batch * (height + 2) * (width + 2) + 4095) // 4096,
                          wp=width + 2, chunks=chunks, srcs=f"{chunks}:{block},{chunks}:{block}",
                          prologue=1, add=2, combine=256)
        fold_streams, broadcast_streams = [], []
        for first in range(0, channels, 128):
            moved = min(128, padded - first) // 64
            fold_streams.append(stream(groups=batch, wp=width + 2, chunks=moved, in_cin=block,
                                       out_rs=folded, fold=height))
            broadcast_streams.append(stream(groups=batch, wp=width + 2, chunks=moved, in_cin=block,
                                            out_rs=block, unfold=height))
        conv = stream(groups=2 if channels <= 64 else 1, wp=3, chunks=folded // 64,
                      in_cin=folded, classes=f"0,{folded//64},0,0,0", prologue=2, narrow=int(channels <= 64))
        divide = stream(groups=1, wp=3, chunks=chunks, srcs=f"{chunks}:{block},{chunks}:{block}",
                        prologue=1, add=2, combine=256, divide=1)
        blocks = (channels + 127) // 128
        schedule = [full_sum] * blocks + fold_streams + [conv] * blocks + [divide] * blocks
        schedule += [divide] * blocks + broadcast_streams
        ready = _C.compile_program_streams(schedule)
        assert ready["status"] == "ready", ready
        print(name, "ACTUAL MEAN KEYS READY", flush=True)
    if not args.case:
        ready = _C.compile_program_streams([stream(groups=2, wp=3, chunks=1, in_cin=64,
                                                   classes="0,1,0,0,0", prologue=2, narrow=1)])
        assert ready["status"] == "ready", ready
    raise SystemExit(0)

if args.capture_only:
    args.capture_only.mkdir(exist_ok=True)

for name, shape in cases:
    batch, channels, height, width = shape
    cpu = torch.randn(shape, generator=torch.Generator().manual_seed(41)).bfloat16()
    gradient = torch.randn((batch, channels, 1, 1), generator=torch.Generator().manual_seed(42)).bfloat16()
    reference = cpu.mean((2, 3), keepdim=True)
    reference_float = cpu.float().mean((2, 3), keepdim=True)
    expected_gradient = gradient.expand(shape) / (height * width)
    for step in range(3 if name == "head128" else 2):
        _C.record_program_streams(True)
        xdna_train.set_npu_mode(0 if args.capture_only else 2)
        x = cpu.to("xdna").requires_grad_(True)
        packs_before = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.src_rows", {}).get("calls", 0)
        before = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.constant_weights", {}).get("calls", 0)
        context = xdna_train.lazy_graph_capture()
        with context as graph:
            # Alternate axis order/sign and keepdim without changing the mean.
            y = (torch.nn.functional.adaptive_avg_pool2d(x, 1) if step == 2 else
                 x.mean((2, 3) if step == 0 else (-1, -2), keepdim=step == 0))
            y.backward(gradient.to("xdna").reshape(y.shape))
            result, dx = y.cpu().reshape(reference.shape), x.grad.cpu()
        records = _C.record_program_streams(False)
        if args.capture_only:
            (args.capture_only / f"{name}_{step}.json").write_text(json.dumps({"graph": graph, "plan": _C.plan_step_graph(graph)}))
            continue
        streams = [s for record in records for s in record["streams"]]
        assert any(s.get("selectors", {}).get("fold") == height for s in streams), (name, step, "no NPU fold", records)
        assert any(s.get("selectors", {}).get("unfold") == height for s in streams), (name, step, "no NPU broadcast", records)
        blocks = (channels + 127) // 128
        assert sum(bool(s.get("selectors", {}).get("divide")) for s in streams) == 2 * blocks, (name, step, "host division", records)
        assert sum(bool(s.get("selectors", {}).get("combine")) and not s.get("selectors", {}).get("divide")
                   for s in streams) == blocks, (name, step, "host materialization", records)
        ok, error, bound = within(result.detach().float(), reference.float(), reference_float)
        assert ok, (name, "mean", error, bound)
        assert torch.equal(dx, expected_gradient), (name, "gradient", (dx - expected_gradient).abs().max())
        if name.startswith("channels"):
            packs = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.src_rows", {}).get("calls", 0) - packs_before
            assert packs == 2, (name, step, "internal rows were repacked", packs)
        after = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.constant_weights", {}).get("calls", 0)
        assert after - before == int(step == 0), (name, "constant repack", before, after)
    print(name, "metadata OK" if args.capture_only else "NPU mean, exact gradient and cached weights OK", flush=True)

if args.case:
    print("ALL OK", flush=True)
    raise SystemExit(0)

# Frozen coefficients can still be changed explicitly. Their cached objects
# must invalidate on that write, not only on storage replacement.
if not args.capture_only:
    image = torch.full((4, 64, 1, 1), 0.25, dtype=torch.bfloat16).to("xdna")
    weight = torch.eye(64, dtype=torch.bfloat16).reshape(64, 64, 1, 1).to("xdna")
    for step in range(3):
        if step == 2:
            weight.mul_(0.5)
        before = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.constant_weights", {}).get("calls", 0)
        result = torch.convolution(image, weight, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1).cpu()
        assert torch.equal(result, torch.full_like(result, 0.125 if step == 2 else 0.25))
        after = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.constant_weights", {}).get("calls", 0)
        assert after - before == int(step != 1), ("mutable constant", step, before, after)
    print("frozen weight cache invalidates on explicit mutation OK", flush=True)

# Dtypes and axes outside this lowering retain native mean/autograd semantics.
x = torch.randn(2, 3, 4, 5, requires_grad=True)
reference = x.mean(1)
reference.sum().backward()
y = x.detach().to("xdna").requires_grad_(True)
result = y.mean(1)
result.sum().backward()
assert torch.equal(result.cpu(), reference.detach()) and torch.equal(y.grad.cpu(), x.grad)
print("ALL OK", flush=True)
