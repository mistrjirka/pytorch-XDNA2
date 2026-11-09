#!/usr/bin/env python3
"""Hardware: a conv reading a cat (and an upsample of a cat) copies its input
into zero-padded rows its dW reads in place.

Two 128-channel conv-BN-ReLU branches, cat to 256 channels (style_net's
decoder: optionally a nearest 2x upsample of the cat), then a conv.  Each
cat part spans whole 128-channel blocks, so the reading conv's stage writes
one sum-engine copy per block (step_plan::Stage::copy_input).
Narrow parts (unet's 128 + 64 and 64 + 32): one copy per 64-channel chunk,
written at its channel offset into the copy's block rows.  A last part
that is a host tensor (the lab models' and style_net's 3-channel image,
128 + 64 + 3 = 195) is copied from its host rows, whose padded channels are
zero, so the dW reads 195 channels in place.  Per step the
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
    def __init__(self, up, ca=128, cb=128, img=0):
        super().__init__()
        self.c0 = nn.Conv2d(64, ca, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(ca)
        self.c1 = nn.Conv2d(ca, cb, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cb)
        self.c2 = nn.Conv2d(ca + cb + img, 8, 3, padding=1)
        self.up = up

    def forward(self, x, im):
        a = F.relu(self.b0(self.c0(x)))
        b = F.relu(self.b1(self.c1(a)))
        y = torch.cat([a, b] + ([im] if im is not None else []), 1)
        if self.up:
            y = F.interpolate(y, scale_factor=2, mode="nearest")
        return self.c2(y)


def grads(up, x, t, dev, dtype, steps, count=False, ca=128, cb=128, img=0):
    torch.manual_seed(0)
    m = Net(up, ca, cb, img).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    im = x[:, :img].to(dev, dtype) if img else None
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            copies = xdna_train.allocator_stats()["lazy_graph_input_copies"]
        m.zero_grad(set_to_none=True)
        loss = (m(xd, im).float() * td.float()).sum()
        loss.backward()
        loss.item()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
        return g, packs, xdna_train.allocator_stats()["lazy_graph_input_copies"] - copies
    return g


# (up, ca, cb, host dW packs per step).  64+32: the 32-channel branch's
# gradient slice starts at channel 64, not a block boundary, so its BatchNorm
# backward runs per op and c1's dY arrives as 32-wide rows the dW cannot read.
# TODO(step 7): backward stages reading slices at 64-channel offsets.
for up, ca, cb, want, img in ((False, 128, 128, 2, 0), (True, 128, 128, 2, 0), (False, 128, 64, 2, 0),
                              (True, 128, 32, 2, 0), (True, 64, 32, 3, 0), (False, 128, 64, 2, 3)):
    s = 32 if up else 16
    x = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, 8, s, s, generator=torch.Generator().manual_seed(2))
    name = ("upsampled cat" if up else "cat") + f" {ca}+{cb}" + (f"+image {img}" if img else "")
    g, packs, copies = grads(up, x, t, "xdna", torch.bfloat16, 3, count=True, ca=ca, cb=cb, img=img)
    check(f"{name}: the conv copies its input once per step", copies == 1, str(copies))
    check(f"{name}: dW host packs per step: {want}", packs == want, str(packs))
    b = grads(up, x, t, "cpu", torch.bfloat16, 1, ca=ca, cb=cb, img=img)
    f = grads(up, x, t, "cpu", torch.float32, 1, ca=ca, cb=cb, img=img)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
