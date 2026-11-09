#!/usr/bin/env python3
"""Hardware: a 1x1 conv's dW reads its activation input in place.

conv-BN-LeakyReLU, then a 1x1 conv (style_net's conv12), for 64 and 128
channels. The 1x1 stride-1 dW is the centre tap of the 3x3 dW of the same X
(dw_by_3x3 Center), so the activation becomes a copy stage that writes
zero-padded rows, as for a 3x3 dW. Per step the only dW host packs are c0's X
(the image) and c1's dY (the loss gradient). Gradients match CPU fp32 within
the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_center_dw_rows.py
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


class Head(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.c1 = nn.Conv2d(c, 8, 1)

    def forward(self, x):
        return self.c1(F.leaky_relu(self.b0(self.c0(x)), 0.2))


def grads(c, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Head(c).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
        m.zero_grad(set_to_none=True)
        loss = (m(xd).float() * td.float()).sum()
        loss.backward()
        loss.item()  # a read loss keeps c1's forward live, as in training
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        return g, xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
    return g


for c in (64, 128):
    x = torch.randn(8, c, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, 8, 16, 16, generator=torch.Generator().manual_seed(2))
    name = f"C {c}"
    g, packs = grads(c, x, t, "xdna", torch.bfloat16, 3, count=True)
    check(f"{name}: dW host packs per step: c0's X and c1's loss gradient only", packs == 2, str(packs))
    b = grads(c, x, t, "cpu", torch.bfloat16, 1)
    f = grads(c, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
