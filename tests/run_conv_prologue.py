#!/usr/bin/env python3
"""Stage 7 (XDNA_CONV_PROLOGUE): a conv3x3w whose input is a lazy BatchNorm /
activation of another conv's output (or that output itself) applies the
pointwise on the NPU core and reads the producer's rows directly, so the host
does not pack that input.  The core rounds the BatchNorm scale to bf16 and
skips the eager path's bf16 rounding between BatchNorm and activation, so
results differ from the feature off (a child process).  The check is the
plan's tolerance: error vs an FP32 CPU run of the same weights no worse than
the feature off plus one bf16 step.

The chain runs as two pieces (B24 32x32: 14 groups), so it also covers the
per-piece first row of the prologue objects (a wrong row zeroes the wrong
padding rows: errors of tens of percent).  c1 is above the NPU dW size floor:
it takes the prologue too, and a materialize dispatch (P1) writes its
transformed input as rows for the dW, so its weight gradient checks those
rows (a wrong row or margin shows as a dW error).  The BatchNorm weights are random: the scale is weight * invstd with invstd
already bf16, so with weight 1 it is exact in bf16 and nothing would differ.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_prologue.py
"""
import os
import subprocess
import sys
import tempfile

# The per-op path (the step planner's fallback, and every op of a
# shape-learning first step): its own counters, not the planned chains'.
os.environ["XDNA_LAZY_GRAPH"] = "0"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c0 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.n0 = nn.BatchNorm2d(128)
        self.c1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(128)
        self.c2 = nn.Conv2d(128, 64, 3, padding=1, bias=False)
        self.c3 = nn.Conv2d(64, 64, 3, padding=1, bias=False)

    def forward(self, x):
        a = F.leaky_relu(self.n0(self.c0(x)), 0.2)   # c1 reads c0's rows + BN + LeakyReLU
        b = F.relu(self.n1(self.c1(a)))              # c2: BN + ReLU
        return self.c3(self.c2(b))                    # c3: the rows of c2 as they are


def model_and_input():
    torch.manual_seed(0)
    net = Net()
    with torch.no_grad():
        for bn in (net.n0, net.n1):
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    return net.bfloat16(), torch.randn(24, 64, 32, 32).bfloat16()


def fp32_reference():
    net, x = model_and_input()
    net = net.float()
    y = net(x.float())
    loss = y.square().mean()
    loss.backward()
    out = {"loss": loss.detach().reshape(1), "y": y.detach()}
    out.update({n: p.grad for n, p in net.named_parameters()})
    return out


def run():
    net, x = model_and_input()
    net, x = net.to("xdna"), x.to("xdna")
    out = {}
    for step in range(2):  # the second step runs with every stream built
        net.zero_grad(set_to_none=True)
        xdna_train.reset_mapped_cpu_stats()
        r0 = xdna_train.allocator_stats()["conv3x3w_prologue_runs"]
        m0 = xdna_train.allocator_stats()["conv3x3w_materialize_runs"]
        y = net(x)
        loss = y.float().square().mean()
        loss.backward()
        out["loss"] = loss.detach().cpu().reshape(1)
        out["y"] = y.detach().float().cpu()
        for n, p in net.named_parameters():
            out[n] = p.grad.float().cpu()
    out["prologue_runs"] = torch.tensor([xdna_train.allocator_stats()["conv3x3w_prologue_runs"] - r0])
    out["materialize_runs"] = torch.tensor([xdna_train.allocator_stats()["conv3x3w_materialize_runs"] - m0])
    out["packs"] = torch.tensor([xdna_train.mapped_cpu_stats().get("npu_conv3x3w.pack", {"calls": 0})["calls"]])
    return out


if os.environ.get("_PROLOGUE_CHILD"):
    torch.save(run(), os.environ["_PROLOGUE_CHILD"])
    sys.exit(0)

# The reference child runs first: while this process holds NPU hardware
# contexts, a second process may not get its own.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "off.pt")
    env = dict(os.environ, XDNA_CONV_PROLOGUE="0", _PROLOGUE_CHILD=path)
    child = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    if child.returncode != 0:
        print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
        sys.exit(1)
    ref = torch.load(path)

got = run()
fp32 = fp32_reference()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def rel(a, b):
    return ((a - b).square().mean() / b.square().mean()).sqrt().item()


check("prologue used (c1, c2, c3)", got["prologue_runs"].item() == 3, str(got["prologue_runs"].item()))
check("c1's dW input materialized", got["materialize_runs"].item() == 1, str(got["materialize_runs"].item()))
check("prologue off in the reference", ref["prologue_runs"].item() == 0, str(ref["prologue_runs"].item()))
check("fewer host packs", got["packs"].item() < ref["packs"].item(),
      f"{got['packs'].item()} vs {ref['packs'].item()}")
BF16_STEP = 2.0 ** -8
for name in fp32:
    e_on, e_off = rel(got[name], fp32[name]), rel(ref[name], fp32[name])
    check(f"{name} vs FP32 within prologue off + 1 bf16 step", e_on <= e_off + BF16_STEP,
          f"{100 * e_on:.3f}% (off {100 * e_off:.3f}%)")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
