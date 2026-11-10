#!/usr/bin/env python3
"""Per-pixel channel sums export from conv and elementwise producer tiles.

The CPU oracle uses the NPU producer's actual BF16 values. This separates
channel-reduction accuracy from the convolution's BFP16 operand rounding.
"""
import os
os.environ["XDNA_LAZY_GRAPH"] = "1"

import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

xdna_train.register_xdna_device()
torch.manual_seed(0)


def ordered(bits):
    raw = bits.view(torch.int16).to(torch.int32) & 0xffff
    return torch.where(raw & 0x8000 != 0, 0x8000 - (raw & 0x7fff), 0x8000 + raw)


for channels, product, axis in ((3, True, 1), (35, True, -3), (65, False, 1), (128, False, -3)):
    conv = nn.Conv2d(64, channels, 1, bias=False).to("xdna", torch.bfloat16)
    x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
    target = torch.randn(8, 1, 16, 16).bfloat16().to("xdna")

    def forward():
        source = conv(x)
        if product:
            source = source * source
        source.retain_grad()
        reduced = source.sum(dim=axis, keepdim=True)
        loss = (reduced * target).sum()
        loss.backward()
        loss.item()
        return source, reduced

    # Metadata-only capture also checks that unrelated axes/dtypes are not
    # silently interpreted as the tile's channel reduction.
    xdna_train.set_npu_mode(0)
    try:
        with xdna_train.lazy_graph_capture() as nodes:
            forward()
        plan = _C.plan_step_graph(nodes)
    finally:
        xdna_train.set_npu_mode(2)
    placements = [where for _, op, where in plan["placement"] if op == "aten::sum.IntList_out"]
    assert placements and all(p.endswith(" unary") for p in placements), placements
    conv.zero_grad(set_to_none=True)
    _C.record_program_streams(True)
    try:
        source, reduced = forward()
        got = reduced.detach().cpu()
        actual_source = source.detach().cpu()
        grad = source.grad.cpu()
    finally:
        records = _C.record_program_streams(False)
    streams = [stream for record in records for stream in record["streams"]]
    assert any(stream.get("selectors", {}).get("channel_sum") for stream in streams), "no channel-sum kernel ran"
    expected = actual_source.sum(dim=axis, keepdim=True)
    distance = (ordered(got) - ordered(expected)).abs()
    assert int(distance.max()) <= 1, (channels, int(distance.max()))
    want_grad = target.cpu().expand_as(actual_source)
    assert torch.equal(grad, want_grad), (channels, "channel-sum backward changed the broadcast gradient")
    print(f"C {channels}, {'product' if product else 'conv'}: NPU channel sum, max {int(distance.max())} ULP, gradient exact", flush=True)

# These are real reductions, but not this attachment's layout. Keep them
# explicit coverage work rather than selecting a wrong channel export.
xdna_train.set_npu_mode(0)
try:
    with xdna_train.lazy_graph_capture() as nodes:
        value = conv(x)
        a = value.sum(dim=2, keepdim=True)
        b = value.sum(dim=1, keepdim=False)
        c = value.sum(dim=1, keepdim=True, dtype=torch.float32)
        a.cpu(), b.cpu(), c.cpu()
    plan = _C.plan_step_graph(nodes)
finally:
    xdna_train.set_npu_mode(2)
where = [w for _, op, w in plan["placement"] if op == "aten::sum.IntList_out"]
assert len(where) == 3 and all("channel sum: needs" in w for w in where), where
print("ALL OK", flush=True)
