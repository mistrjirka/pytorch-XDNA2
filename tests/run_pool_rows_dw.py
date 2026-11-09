#!/usr/bin/env python3
"""Hardware: a conv's dW reads a max pool's rows in place.

conv-BN-ReLU, a max pool (2x2 stride 2, and 3x3 stride 2 pad 1 as after
ResNet's stem), then a conv, for 64 and 128 channels. The pool's max engine
zeroes its output rows at padding pixels (conv3x3w_kernel.cc max_mask), so
the second conv's dW takes those rows as X without a host pack. Per step the
only dW host packs are c0's X (the image) and c1's dY (the loss gradient).
Gradients match CPU fp32 within the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_pool_rows_dw.py
"""
import os
import sys

os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"  # counts the dW operand host packs

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xdna_train
from npu_tolerance import within

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Pooled(nn.Module):
    def __init__(self, c, pool):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.pool = pool
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)

    def forward(self, x):
        return self.c1(self.pool(torch.relu(self.b0(self.c0(x)))))


POOLS = {"2x2": lambda: nn.MaxPool2d(2), "3x3 stride 2": lambda: nn.MaxPool2d(3, 2, 1)}


def grads(c, pool, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Pooled(c, POOLS[pool]()).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
        m.zero_grad(set_to_none=True)
        loss = (m(xd).float() * td.float()).sum()
        loss.backward()
        # Read as training does: an unread loss makes c1's forward dead (its
        # backward needs no forward values), and the pool then runs alone on
        # the host.
        loss.item()
        # Read every step, as an optimizer does: the counters see one step.
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        return g, xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
    return g


for c in (64, 128):
    x = torch.randn(8, c, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, c, 8, 8, generator=torch.Generator().manual_seed(2))
    for pool in POOLS:
        name = f"C {c} pool {pool}"
        g, packs = grads(c, pool, x, t, "xdna", torch.bfloat16, 3, count=True)
        check(f"{name}: dW host packs per step: c0's X and c1's loss gradient only", packs == 2, str(packs))
        b = grads(c, pool, x, t, "cpu", torch.bfloat16, 1)
        f = grads(c, pool, x, t, "cpu", torch.float32, 1)
        for n in g:
            ok, err, bound = within(g[n], b[n], f[n])
            check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
