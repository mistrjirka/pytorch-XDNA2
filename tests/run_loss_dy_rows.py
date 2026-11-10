#!/usr/bin/env python3
"""Hardware: a narrow head's dW reads the loss gradient in place.

conv-BN-LeakyReLU, then a 1x1 conv to 1 or 3 channels and a squared-error or L1 loss
(unet's and style_net's heads). The loss backward runs as NPU sum stages, whose
source prologues zero the padding positions and the channels past each
source's own, so the gradient rows are zero-padded with zero padded channels
(results_rows): the head's dW reads them as dY in place. Per step the only dW
host pack is c0's X (the image). Gradients match CPU fp32 within the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_loss_dy_rows.py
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
    def __init__(self, c, out):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.c1 = nn.Conv2d(c, out, 1)

    def forward(self, x):
        return self.c1(F.leaky_relu(self.b0(self.c0(x)), 0.2))


def grads(c, out, loss_fn, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Head(c, out).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
        m.zero_grad(set_to_none=True)
        loss = loss_fn(m(xd), td)
        loss.backward()
        loss.item()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        return g, xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
    return g


def squared_error(y, t):
    # Decomposed (sub, pow, mean), as lab04's perceptual loss; aten's single
    # mse_loss op is not an NPU stage (its backward runs on the host).
    return ((y - t) ** 2).mean()


for out, loss_name, loss_fn in ((1, "squared error", squared_error), (3, "l1", F.l1_loss)):
    c = 64
    x = torch.randn(8, c, 32, 32, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, out, 32, 32, generator=torch.Generator().manual_seed(2))
    name = f"{out}-channel {loss_name} head"
    g, packs = grads(c, out, loss_fn, x, t, "xdna", torch.bfloat16, 3, count=True)
    check(f"{name}: dW host packs per step: c0's X only", packs == 1, str(packs))
    b = grads(c, out, loss_fn, x, t, "cpu", torch.bfloat16, 1)
    f = grads(c, out, loss_fn, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
