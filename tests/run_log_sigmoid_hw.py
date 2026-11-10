#!/usr/bin/env python3
"""Log-sigmoid exports preserve fresh tuple results and NPU-only split inputs."""
import argparse
import json
import os
from pathlib import Path

os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--capture-only", type=Path, help="save real mode-0 graphs without NPU commands")
args = parser.parse_args()
if args.capture_only:
    args.capture_only.mkdir()
    xdna_train.set_npu_mode(0)
else:
    xdna_train.set_npu_mode(2)
torch.manual_seed(17)


def ordered(tensor):
    bits = tensor.view(torch.int16).to(torch.int32) & 0xffff
    return torch.where(bits & 0x8000 != 0, 0x8000 - (bits & 0x7fff), 0x8000 + bits)


def close_bf16(got, expected, limit, label):
    assert got.shape == expected.shape, (label, got.shape, expected.shape)
    assert torch.equal(torch.isnan(got), torch.isnan(expected)), (label, "NaN classes")
    assert torch.equal(torch.isinf(got), torch.isinf(expected)), (label, "infinity classes")
    finite = torch.isfinite(expected)
    distance = (ordered(got) - ordered(expected)).abs()
    maximum = int(distance[finite].max()) if finite.any() else 0
    assert maximum <= limit, (label, maximum)
    return maximum


def record(name, function):
    if args.capture_only:
        with xdna_train.lazy_graph_capture() as graph:
            result = function()
        (args.capture_only / (name + ".json")).write_text(json.dumps(graph, indent=1))
        plan = _C.plan_step_graph(graph)
        placements = [where for _, op, where in plan["placement"] if op == "aten::log_sigmoid_forward."]
        assert placements and all(where.endswith(" unary") for where in placements), placements
        print(name, "captured", len(graph), "nodes", flush=True)
        return result, []
    _C.record_program_streams(True)
    try:
        result = function()
    finally:
        records = _C.record_program_streams(False)
    streams = [stream for entry in records for stream in entry["streams"]]
    assert any(stream.get("selectors", {}).get("log_sigmoid") for stream in streams), "no log-sigmoid NPU export"
    return result, streams


for channels in (3, 65, 128):
    conv = nn.Conv2d(64, channels, 1, bias=False).to("xdna", torch.bfloat16)
    x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
    target = torch.randn(8, channels, 16, 16).bfloat16().to("xdna")

    def step():
        conv.zero_grad(set_to_none=True)
        source = conv(x)
        source.retain_grad()
        value, buffer = torch.ops.aten.log_sigmoid_forward(source)
        loss = (value * target).sum()
        loss.backward()
        loss.item()
        return source, value, buffer

    # The unsupported backward first learns its metadata eagerly, which
    # flushes the forward before its unary can join the producer submission.
    # Learn that schema on the CPU before requiring actual NPU exports.
    if not args.capture_only:
        xdna_train.set_npu_mode(0)
        try:
            step()
        finally:
            xdna_train.set_npu_mode(2)
    (source, value, buffer), streams = record("saved_" + str(channels), step)
    raw, actual, saved = source.detach().cpu(), value.detach().cpu(), buffer.detach().cpu()
    expected, expected_saved = torch.ops.aten.log_sigmoid_forward(raw)
    distance = close_bf16(actual, expected, 1, "value")
    close_bf16(saved, expected_saved, 0, "saved buffer")
    gradient = torch.ops.aten.log_sigmoid_backward(target.cpu(), raw, expected_saved)
    close_bf16(source.grad.cpu(), gradient, 0, "backward reads the NPU saved buffer")
    # Retain only the secondary result while the next producer reuses its rows.
    del source, value
    conv.zero_grad(set_to_none=True)
    with torch.no_grad():
        conv(x).cpu()
    close_bf16(buffer.cpu(), expected_saved, 0, "saved buffer survives its sibling and producer")
    mode = "metadata/CPU reference" if args.capture_only else "NPU"
    print(mode, "C", channels, "log-sigmoid max", distance, "ULP, buffer and gradient exact", flush=True)
    if not args.capture_only:
        _C.retire_idle_program_contexts()


# The real sliced head also has tanh and sigmoid readers. The log-sigmoid
# buffer is unused here, as in BCE, but its value must stay on the NPU even
# when the complete fused kernel exceeds code capacity.
conv = nn.Conv2d(64, 4, 1, bias=False).to("xdna", torch.bfloat16)
x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")


def head():
    with torch.no_grad():
        source = conv(x)
        tanh = source[:, :3].tanh()
        sigmoid = source[:, 3:].sigmoid()
        value = torch.ops.aten.log_sigmoid_forward(source[:, 3:])[0]
        xdna_train.synchronize()
    return source, tanh, sigmoid, value


if not args.capture_only:
    head()
packs_before = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.src_rows", {}).get("calls", 0)
(source, tanh, sigmoid, value), streams = record("sliced_head", head)
raw = source.cpu()
close_bf16(tanh.cpu(), raw[:, :3].tanh(), 0, "head tanh")
close_bf16(sigmoid.cpu(), raw[:, 3:].sigmoid(), 0, "head sigmoid")
close_bf16(value.cpu(), torch.nn.functional.logsigmoid(raw[:, 3:]), 1, "head log-sigmoid")
if not args.capture_only:
    packs = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.src_rows", {}).get("calls", 0) - packs_before
    assert packs == 1, ("an internal unary input crossed the host", packs)
    _C.retire_idle_program_contexts()
print("SLICED HEAD METADATA OK" if args.capture_only else
      "SLICED HEAD: all three unary operations on NPU, only the image packed", flush=True)


# Two complete log-sigmoid tuples plus raw rows require five output drains.
# Split at a stage barrier, never between a value and its saved buffer.
def two_tuples():
    with torch.no_grad():
        source = conv(x)
        first = torch.ops.aten.log_sigmoid_forward(source)
        second = torch.ops.aten.log_sigmoid_forward(source)
        xdna_train.synchronize()
    return source, first, second


(source, first, second), streams = record("two_tuples", two_tuples)
expected, saved = torch.ops.aten.log_sigmoid_forward(source.cpu())
for value, buffer in (first, second):
    close_bf16(value.cpu(), expected, 1, "split tuple value")
    close_bf16(buffer.cpu(), saved, 0, "split tuple buffer")
if not args.capture_only:
    split = [stream for stream in streams if stream.get("selectors", {}).get("log_sigmoid") and
             stream.get("selectors", {}).get("mat")]
    assert split, "the five-drain node set did not use an NPU materialize pass"
    assert any("--exports 2" in stream["arguments"] for stream in split), split
print("ALL OK", flush=True)
