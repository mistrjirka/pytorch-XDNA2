#!/usr/bin/env python3
"""Stage 7 (XDNA_CONV_PROLOGUE): a conv3x3w whose input is a lazy BatchNorm /
activation of another conv's output (or that output itself) applies the
pointwise on the NPU core and reads the producer's rows directly, so the host
does not pack that input.  The core rounds the BatchNorm scale to bf16 and
skips the eager path's bf16 rounding between BatchNorm and activation, so
results differ from CPU bf16 by more than its rounding.  The check is the
NPU tolerance (tests/npu_tolerance.py) vs CPU fp32 and bf16 runs of the same
weights.

The chain runs as two pieces (B24 32x32: 14 groups), so it also covers the
per-piece first row of the prologue objects (a wrong row zeroes the wrong
padding rows: errors of tens of percent).  Each conv is a one-node plan
(step 6; eager mode records and runs it at once).  The backward stages read
the act backward's gradient rows only through a padding-zeroing prologue
(grad_rows): a direct read of a conv's rows took its border outputs as the
3x3 neighbours and put n0.bias 16 % off fp32 (prologue off: 6 %).  The
BatchNorm weights are random: the scale is weight * invstd with invstd
already bf16, so with weight 1 it is exact in bf16 and nothing would differ.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_prologue.py
"""
import os
import sys

# Eager mode: every conv is a one-node plan, the other ops run per op.
os.environ["XDNA_LAZY_GRAPH"] = "0"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
import npu_tolerance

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


def cpu_reference(dtype):
    net, x = model_and_input()
    net = net.to(dtype)
    y = net(x.to(dtype))
    loss = y.float().square().mean()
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
        r0 = xdna_train.allocator_stats()["lazy_graph_chains"]
        y = net(x)
        loss = y.float().square().mean()
        loss.backward()
        out["loss"] = loss.detach().cpu().reshape(1)
        out["y"] = y.detach().float().cpu()
        for n, p in net.named_parameters():
            out[n] = p.grad.float().cpu()
    stats = xdna_train.mapped_cpu_stats()
    calls = lambda key: stats.get(key, {"calls": 0})["calls"]
    out["chains"] = torch.tensor([xdna_train.allocator_stats()["lazy_graph_chains"] - r0])
    out["per_op"] = torch.tensor([calls("npu_conv3x3w.fwd.run") + calls("npu_conv3x3w.dx.run")])
    out["packs"] = torch.tensor([calls("npu_conv3x3w.pack")])
    return out


got = run()
fp32, bf16 = cpu_reference(torch.float32), cpu_reference(torch.bfloat16)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


check("convs run as one-node plans", got["chains"].item() >= 4, str(got["chains"].item()))
check("no per-op conv forward or dX", got["per_op"].item() == 0, str(got["per_op"].item()))
check("no host pack of a conv input (the prologues read the rows)", got["packs"].item() == 0,
      str(got["packs"].item()))
for name in fp32:
    ok, error, bound = npu_tolerance.within(got[name], bf16[name], fp32[name])
    check(f"{name} within the NPU tolerance of fp32", ok, f"{100 * error:.3f}% (bound {100 * bound:.3f}%)")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
