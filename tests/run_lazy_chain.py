#!/usr/bin/env python3
"""Plan step 4 (c): with the lazy graph on, a forward chain of conv3x3w stage
engines (conv -> BatchNorm -> LeakyReLU -> conv -> BatchNorm -> residual add
-> LeakyReLU, style_net's ResBlock; the second block with in-place ReLU)
runs as ONE NPU submission on the forward
program, and its backward (activation backward as dX epilogues, BatchNorm
backward as coef + sum stages, the skip gradient as an identity tap) as ONE
on the backward program.  Mixed widths: stem 128 -> 64, a 64-channel block
(narrow rows), a 64 -> 128 stride-2 transition conv (forward: phase run +
direct 4 cin input; backward: phase dX convs + merge + identity epilogue), a
128-channel block on the half grid; conv bias (before a BatchNorm and on the
stem) as a ones chunk.  Checked against the graph off (every op on its own) in a child
process and against an FP32 CPU reference: the chain is not bit-equal (its
BatchNorm coefficients are fp32, eager rounds mean and variance to bf16), so
it must be as close to FP32 as the graph-off path.  Weights stay frozen (lr
0) so every step computes the same values.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_chain.py
"""
import os
import subprocess
import sys
import tempfile

os.environ["XDNA_LAZY_GRAPH"] = "0" if os.environ.get("_LAZY_CHAIN_CHILD") else "1"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
from xdna_train.device import _C  # noqa: E402
DEV = "xdna"
STEPS = 3


class Block(nn.Module):
    """style_net's ResBlock; relu=True: in-place ReLU (resnet's) instead of
    LeakyReLU, whose backward is threshold_backward on the result."""

    def __init__(self, c, relu=False, bias=False):
        super().__init__()
        self.act = (lambda v: F.relu(v, inplace=True)) if relu else (lambda v: F.leaky_relu(v, 0.2))
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=bias)
        self.norm1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = self.act(self.norm1(self.conv1(x)))
        return self.act(self.norm2(self.conv2(y)) + x)


def model():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=True), Block(64, bias=True),
                        nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), Block(128, relu=True)).bfloat16()
    for m in net.modules():  # away from the init (gamma 1, beta 0)
        if isinstance(m, nn.BatchNorm2d):
            m.weight.data = (torch.randn(m.num_features) * 0.3 + 1).bfloat16()
            m.bias.data = (torch.randn(m.num_features) * 0.3).bfloat16()
    return net, torch.randn(8, 128, 16, 16).bfloat16()


def train(dev=DEV, dtype=torch.bfloat16):
    net, x = model()
    net, x = net.to(dev, dtype), x.to(dev, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=0.0)
    losses, runs = [], []
    for _ in range(STEPS):
        r0 = _C.conv3x3w_npu_runs()  # step 1 runs eagerly (learns the shapes), then recorded
        opt.zero_grad(set_to_none=True)
        y = net(x)
        loss = y.float().square().mean()
        loss.backward()
        out = {"y": y.detach().cpu().float()}
        out.update({n: p.grad.cpu().float() for n, p in net.named_parameters()})
        opt.step()
        losses.append(loss.item())
        runs.append(_C.conv3x3w_npu_runs() - r0)
    out["losses"] = torch.tensor(losses)
    out["npu_runs"] = runs
    out.update({n: b.cpu().float() for n, b in net.named_buffers() if "running" in n})
    return out


if os.environ.get("_LAZY_CHAIN_CHILD"):
    torch.save(train(), os.environ["_LAZY_CHAIN_CHILD"])
    sys.exit(0)

# The reference first: while this process holds NPU contexts, a second
# process may not get its own.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "eager.pt")
    child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _LAZY_CHAIN_CHILD=path),
                           capture_output=True, text=True)
    if child.returncode != 0:
        print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
        sys.exit(1)
    ref = torch.load(path)

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item()


fp32 = train("cpu", torch.float32)
s0 = xdna_train.allocator_stats()
got = train()
s1 = xdna_train.allocator_stats()
chains = s1["lazy_graph_chains"] - s0["lazy_graph_chains"]
stages = s1["lazy_graph_chain_stages"] - s0["lazy_graph_chain_stages"]
bwd = s1["lazy_graph_backward_chains"] - s0["lazy_graph_backward_chains"]
# Steps 2 and 3: stem + 2 blocks + transition = one forward chain of 16
# stages and one backward chain of 10 (per block: 2 epilogue stages, 2
# BatchNorm backward, the input gradient's sum; the transition's dX inside
# the 64-channel block's first epilogue) each.
# Step 1 records ops while it learns their shapes: partial chains may run.
check("chains ran", chains >= 2 * (STEPS - 1) and bwd >= STEPS - 1 and stages >= 26 * (STEPS - 1),
      f"{chains} chains ({bwd} backward), {stages} stages")
# As close to FP32 as the graph-off path (both bf16).  The gradients'
# absolute errors are larger: LeakyReLU masks flip where the input ~ 0 under
# the bf16 forward (each flip scales an element by 1 / 0.2).
# Every conv of the net runs inside the chains: no per-op conv dispatch is
# left in a steady step (the chain-fused dX are lazy and never read).
check("no per-op conv dispatch", got["npu_runs"][-1] == 0, f"per step {got['npu_runs']} (graph off {ref['npu_runs']})")
for k in (k for k in ref if k != "npu_runs"):
    if fp32[k].abs().max() < 1e-6:  # a bias before a BatchNorm: its gradient is 0 (the BatchNorm cancels it)
        print(f"{k}: skipped (FP32 gradient 0)")
        continue
    e, e_ref = rel(got[k], fp32[k]), rel(ref[k], fp32[k])
    check(f"{k} vs fp32", e <= 1.25 * e_ref + (0.005 if k == "y" or "running" in k else 0.02),
          f"chain {100 * e:.2f}% graph off {100 * e_ref:.2f}%")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
