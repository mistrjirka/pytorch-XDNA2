#!/usr/bin/env python3
"""Hardware: a conv reading a cat (and an upsample of a cat) copies its input
into zero-padded rows its dW reads in place.

Two 128-channel conv-BN-ReLU branches, cat to 256 channels (style_net's
decoder: optionally a nearest 2x upsample of the cat), then a conv.  Each
cat part spans whole 128-channel blocks, so the reading conv's stage writes
one sum-engine copy per block (step_plan::Stage::copy_input).  Per step the
only dW host packs are c0's X (the image) and c2's dY (the loss gradient).
Gradients match CPU fp32 within the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_cat_copy_rows.py
"""
import os
import sys

os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"  # counts the dW operand host packs

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xdna_train
from npu_tolerance import within

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Net(nn.Module):
    def __init__(self, up):
        super().__init__()
        self.c0 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(128)
        self.c1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(128)
        self.c2 = nn.Conv2d(256, 8, 3, padding=1)
        self.up = up

    def forward(self, x):
        a = F.relu(self.b0(self.c0(x)))
        b = F.relu(self.b1(self.c1(a)))
        y = torch.cat([a, b], 1)
        if self.up:
            y = F.interpolate(y, scale_factor=2, mode="nearest")
        return self.c2(y)


def grads(up, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Net(up).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            copies = xdna_train.allocator_stats()["lazy_graph_input_copies"]
        m.zero_grad(set_to_none=True)
        loss = (m(xd).float() * td.float()).sum()
        loss.backward()
        loss.item()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
        return g, packs, xdna_train.allocator_stats()["lazy_graph_input_copies"] - copies
    return g


for up in (False, True):
    s = 32 if up else 16
    x = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, 8, s, s, generator=torch.Generator().manual_seed(2))
    name = "upsampled cat" if up else "cat"
    g, packs, copies = grads(up, x, t, "xdna", torch.bfloat16, 3, count=True)
    check(f"{name}: the conv copies its input once per step", copies == 1, str(copies))
    check(f"{name}: dW host packs per step: c0's X and c2's loss gradient only", packs == 2, str(packs))
    b = grads(up, x, t, "cpu", torch.bfloat16, 1)
    f = grads(up, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
