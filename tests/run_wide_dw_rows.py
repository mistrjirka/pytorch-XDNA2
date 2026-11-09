#!/usr/bin/env python3
"""Hardware: a dW on a grid wider than one packed window (W 96, 128) reads
the forward's wide-grid rows in place: one wide strip, no strips, no packs.

conv-BN-ReLU-conv-BN-ReLU-conv at W 96 and 128: the ReLU outputs get
activation copies (zero-padded rows on the wide grid) and the epilogue rows
serve as dY. Per step only the image X and the loss dY are host-written rows.

unet's decoder at W 96 (a 48-grid conv-BN-ReLU upsampled and concatenated
with a skip): the 96-grid conv's dW X is that lazy composite, written as rows
from its sources. Writing it through the tensor's host bytes instead would
drop the 48-grid rows the backward still reads (one more host-row pack and a
lazy write per step, measured on that variant).

32 channels (unet's narrow layers, W 96 and 48): the rows are 64 wide and the
dW reads one chunk; padded channels only reach dropped gradient columns.
Gradients match CPU fp32 within the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_wide_dw_rows.py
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


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)

    def forward(self, x):
        return self.c2(torch.relu(self.b1(self.c1(torch.relu(self.b0(self.c0(x)))))))


class UpCat(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cs = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bs = nn.BatchNorm2d(c)
        self.cd = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bd = nn.BatchNorm2d(c)
        self.cu = nn.Conv2d(2 * c, c, 3, padding=1, bias=False)

    def forward(self, x):
        s = torch.relu(self.bs(self.cs(x)))
        d = torch.relu(self.bd(self.cd(nn.functional.max_pool2d(s, 2))))
        return self.cu(torch.cat([nn.functional.interpolate(d, scale_factor=2), s], 1))


def grads(c, x, t, dev, dtype, steps, count=False, net=Net):
    torch.manual_seed(0)
    m = net(c).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
        m.zero_grad(set_to_none=True)
        (m(xd).float() * td.float()).sum().backward()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        stats = xdna_train.device.mapped_cpu_stats()
        return g, {k: v["calls"] for k, v in stats.items()}
    return g


for c, w in ((64, 96), (128, 128), (32, 96), (32, 48)):
    x = torch.randn(2, c, w, w, generator=torch.Generator().manual_seed(1))
    t = torch.randn(2, c, w, w, generator=torch.Generator().manual_seed(2))
    name = f"C {c} W {w}"
    g, calls = grads(c, x, t, "xdna", torch.bfloat16, 3, count=True)
    packs = calls.get("npu_conv3x3w.dw.pack", 0)
    check(f"{name}: dW host rows per step: c0's X and c2's loss dY only", packs == 2, str(packs))
    b = grads(c, x, t, "cpu", torch.bfloat16, 1)
    f = grads(c, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")

c, w = 64, 96
x = torch.randn(2, c, w, w, generator=torch.Generator().manual_seed(1))
t = torch.randn(2, c, w, w, generator=torch.Generator().manual_seed(2))
name = f"upsample+cat C {c} W {w}"
g, calls = grads(c, x, t, "xdna", torch.bfloat16, 3, count=True, net=UpCat)
lazy_writes = {k: v for k, v in calls.items() if k.startswith("lazy.write[npu_conv3x3w.dw.pack]")}
check(f"{name}: the composite X is written from its sources", not lazy_writes, str(lazy_writes))
check(f"{name}: dW host rows per step: image X, composite X, loss dY",
      calls.get("npu_conv3x3w.dw.pack", 0) == 3, str(calls.get("npu_conv3x3w.dw.pack")))
check(f"{name}: chain host rows per step: image and loss dY only",
      calls.get("npu_conv3x3w.src_rows", 0) == 2, str(calls.get("npu_conv3x3w.src_rows")))
b = grads(c, x, t, "cpu", torch.bfloat16, 1, net=UpCat)
f = grads(c, x, t, "cpu", torch.float32, 1, net=UpCat)
for n in g:
    ok, err, bound = within(g[n], b[n], f[n])
    check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
