#!/usr/bin/env python3
"""Hardware: a stride-2 input's phases come from the phase run, read by the dW.

A ResNet downsample block (conv-BN-ReLU, then a 3x3 stride-2 conv and a 1x1
stride-2 shortcut of that ReLU output), for 64, 128 and 256 input channels (phase
rows of 256, 512 and 1024 channels).

1. Shortcut created first (s = ds(h); c2(...) + s): autograd records the
   main path's backward first, so the block input's act backward runs as one
   NPU stage (the stride-2 dX and the shortcut's). The forward makes the ReLU
   output's phases with the phase run (zero-padded rows, the BatchNorm and
   ReLU applied) instead of the split, attaches them to the input, and both
   stride-2 dWs read them in place: the 3x3 all four phases, the 1x1 phase
   (0, 0). Per step no stride-2 X is a host pack: only the first conv's X
   (the image) and the two dWs of the loss gradient (c2, ds).
2. Main path first (c2(...) + ds(h)): the shortcut's conv backward is
   recorded before the main path's, so that act backward cannot run before
   the submission making its dY (it ran on stale inputs before the planner
   checked this). It runs on the host now; training must stay correct.

Gradients match CPU fp32 within the NPU bound in both cases.

Run: PYTHONPATH=<repo> python tests/run_phase_rows_dw.py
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


class Down(nn.Module):
    def __init__(self, c, shortcut_first):
        super().__init__()
        self.shortcut_first = shortcut_first
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.c1 = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(2 * c)
        self.c2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, bias=False)
        self.ds = nn.Conv2d(c, 2 * c, 1, stride=2, bias=False)

    def forward(self, x):
        h = torch.relu(self.b0(self.c0(x)))
        if self.shortcut_first:
            s = self.ds(h)
            return self.c2(torch.relu(self.b1(self.c1(h)))) + s
        return self.c2(torch.relu(self.b1(self.c1(h)))) + self.ds(h)


def grads(c, first, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Down(c, first).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            attached = xdna_train.allocator_stats()["lazy_graph_phase_rows"]
        m.zero_grad(set_to_none=True)
        (m(xd).float() * td.float()).sum().backward()
        # Read every step, as an optimizer does: the counters see one step.
        # (Unread steps' backward submissions still run: dead work, TODO.)
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
        return g, packs, xdna_train.allocator_stats()["lazy_graph_phase_rows"] - attached
    return g


# C 256: phase rows of 1024 channels (resnet18 layer4's downsample).
for c in (64, 128, 256):
    x = torch.randn(8, c, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, 2 * c, 8, 8, generator=torch.Generator().manual_seed(2))
    for first in (True, False):
        name = f"C {c} {'shortcut first' if first else 'main first'}"
        g, packs, attached = grads(c, first, x, t, "xdna", torch.bfloat16, 3, count=True)
        if first:
            check(f"{name}: the phase run's rows attached once per step (shared by both stride-2 convs)",
                  attached == 1, str(attached))
            check(f"{name}: dW host packs per step: c0's X and the loss gradient of c2 and ds only", packs == 3, str(packs))
        b = grads(c, first, x, t, "cpu", torch.bfloat16, 1)
        f = grads(c, first, x, t, "cpu", torch.float32, 1)
        for n in g:
            ok, err, bound = within(g[n], b[n], f[n])
            check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")


class Down4(nn.Module):
    """conv-BN-ReLU, then a 4x4 stride-2 pad-1 conv-BN-ReLU (conv_autoencoder's
    encoder) and a conv: the 4x4 conv's dW is the 3x3 dW of the input's four phases as channels
    (dw_operand_geometry::Phases), the phase run's rows."""

    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.c1 = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)
        self.b1 = nn.BatchNorm2d(2 * c)
        self.c2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, bias=False)

    def forward(self, x):
        return self.c2(torch.relu(self.b1(self.c1(torch.relu(self.b0(self.c0(x)))))))


def grads4(c, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Down4(c).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            attached = xdna_train.allocator_stats()["lazy_graph_phase_rows"]
        m.zero_grad(set_to_none=True)
        (m(xd).float() * td.float()).sum().backward()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
        return g, packs, xdna_train.allocator_stats()["lazy_graph_phase_rows"] - attached
    return g


# C 32: the phase run pads each phase to 64 channels (rows of 256); the dW
# reads them as 256 channels and its remap takes 32 per phase (PaddedPhases).
for c in (32, 64, 128):
    x = torch.randn(8, c, 16, 16, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, 2 * c, 8, 8, generator=torch.Generator().manual_seed(2))
    name = f"4x4 stride 2, C {c}"
    g, packs, attached = grads4(c, x, t, "xdna", torch.bfloat16, 3, count=True)
    check(f"{name}: the phase run's rows attached once per step", attached == 1, str(attached))
    check(f"{name}: dW host packs per step: c0's X and c2's loss gradient only", packs == 2, str(packs))
    b = grads4(c, x, t, "cpu", torch.bfloat16, 1)
    f = grads4(c, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")


class Up4(nn.Module):
    """conv-BN-ReLU, then a transposed 4x4 stride-2 conv-ReLU (an autoencoder
    decoder) and a conv: the transposed dW is the 3x3 dW with the ReLU output as its
    dY (TransposedPhases), so that ReLU gets an activation copy (zero-padded
    rows) the dW reads in place. Its X, the phases of the transposed conv's
    gradient, comes from the transposed dX stage's phase run (attached to the
    gradient), also read in place; for C 64 the gradient has 32 channels
    (PaddedPhases)."""

    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c)
        self.t1 = nn.ConvTranspose2d(c, c // 2, 4, stride=2, padding=1)
        self.c2 = nn.Conv2d(c // 2, c // 2, 3, padding=1, bias=False)

    def forward(self, x):
        return self.c2(torch.relu(self.t1(torch.relu(self.b0(self.c0(x))))))


def grads_up(c, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = Up4(c).to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
            attached = xdna_train.allocator_stats()["lazy_graph_phase_rows"]
        m.zero_grad(set_to_none=True)
        (m(xd).float() * td.float()).sum().backward()
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
        return g, packs, xdna_train.allocator_stats()["lazy_graph_phase_rows"] - attached
    return g


for c in (64, 128, 256):
    x = torch.randn(8, c, 8, 8, generator=torch.Generator().manual_seed(1))
    t = torch.randn(8, c // 2, 16, 16, generator=torch.Generator().manual_seed(2))
    name = f"transposed 4x4 stride 2, C {c}"
    g, packs, attached = grads_up(c, x, t, "xdna", torch.bfloat16, 3, count=True)
    # TODO: a transposed conv of more than 128 input channels has no dX stage
    # (tconv_bwd_ok: one block), so C 256 keeps its host split; trigger: a net
    # with such a decoder conv.
    staged = c <= 128
    check(f"{name}: t1's gradient phases attached once per step", attached == int(staged), str(attached))
    # c0's X (the input) and c2's loss dY only: t1's X and dY read in place.
    check(f"{name}: dW host packs per step", packs == (2 if staged else 3), str(packs))
    b = grads_up(c, x, t, "cpu", torch.bfloat16, 1)
    f = grads_up(c, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
