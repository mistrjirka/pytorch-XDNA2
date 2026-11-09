#!/usr/bin/env python3
"""Hardware: a mid-step scalar read that depends on no pending device work does
not split the step's graph.

torchvision's Normalize checks (std == 0).any() inside the forward. That
.item() used to flush the whole pending forward, so the forward was planned
without its backward: no activation copy for the dW, which then packed its X
on the host. Now such a read runs only its own nodes (nothing else pending
depends on them) and the step stays one graph. The net is conv-BN-LeakyReLU
twice: c1's X is the activation, read in place through a copy stage. With
or without the check the dW host packs per step are the same (c0's X, the
image, and c1's dY, the loss gradient) and the gradients are equal. A read
that does depend on pending work (loss.item()) still flushes everything.

Run: PYTHONPATH=<repo> python tests/run_isolated_scalar_read.py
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
C = xdna_train.device._C
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Net(nn.Module):
    def __init__(self, check):
        super().__init__()
        self.check = check
        self.c0 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(64)
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)

    def forward(self, x):
        h = F.leaky_relu(self.b0(self.c0(x)), 0.2)
        if self.check:  # as torchvision.transforms.Normalize
            std = torch.as_tensor([1.0] * 64, dtype=h.dtype, device=h.device)
            if (std == 0).any():
                raise ValueError("std evaluated to zero")
        return self.c1(h)


def run(check, x, t, dev, dtype, steps):
    torch.manual_seed(0)
    m = Net(check).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if dev == "xdna" and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            reads = C.allocator_stats()["lazy_graph_isolated_scalar_reads"]
        m.zero_grad(set_to_none=True)
        loss = (m(xd).float() * td.float()).sum()
        loss.backward()
        loss.item()
    g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if dev != "xdna":
        return g, 0, 0
    packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
    return g, packs, C.allocator_stats()["lazy_graph_isolated_scalar_reads"] - reads


x = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(1))
t = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(2))
g0, packs0, reads0 = run(False, x, t, "xdna", torch.bfloat16, 3)
g1, packs1, reads1 = run(True, x, t, "xdna", torch.bfloat16, 3)
check("without the check: dW host packs per step are c0's X and c1's dY", packs0 == 2, str(packs0))
check("the Normalize check runs only its own nodes", reads1 == 1, str(reads1))
check("with the check: the same dW host packs per step", packs1 == packs0, f"{packs1} vs {packs0}")
for n in g0:
    check(f"{n}: equal gradients with and without the check", torch.equal(g0[n], g1[n]))
b, _, _ = run(True, x, t, "cpu", torch.bfloat16, 1)
f, _, _ = run(True, x, t, "cpu", torch.float32, 1)
for n in g1:
    ok, err, bound = within(g1[n], b[n], f[n])
    check(f"{n}: gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
