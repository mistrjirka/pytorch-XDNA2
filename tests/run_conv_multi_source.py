#!/usr/bin/env python3
"""P2: a conv3x3w whose input is a channel cat (each source with its own lazy
BatchNorm + activation) reads each source directly (conv3x3w.py --srcs): the
cat is never packed.  Sources: an NPU conv's rows, a plain tensor's BatchNorm
(host-written raw rows, the core applies the BatchNorm) and a 3-channel image
(host rows of one partial chunk).  The conv is a one-node plan (its forward
and its dX chains read the sources); its dW checks the transformed cat.
TODO(step 7): the dW packs that cat on the host, as every planned dW input
is packed today (the per-op path's materialize dispatch is gone with it).

Results differ from CPU bf16 by the core's bf16 BatchNorm scale and bfp16
operands.  The check is the NPU tolerance (tests/npu_tolerance.py) vs CPU
fp32 and bf16 runs.  A wrong source address, chunk order or prologue object gives
errors of tens of percent.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_multi_source.py
"""
import os
import sys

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
        self.a = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.na = nn.BatchNorm2d(128)
        self.nb = nn.BatchNorm2d(64)
        self.c = nn.Conv2d(128 + 64 + 3, 64, 3, padding=1, bias=False)

    def forward(self, x, img):
        a = F.leaky_relu(self.na(self.a(x)), 0.2)
        b = F.relu(self.nb(x))
        return self.c(torch.cat([a, b, img], 1))


def model_and_input():
    torch.manual_seed(0)
    net = Net()
    with torch.no_grad():
        for bn in (net.na, net.nb):
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    return net.bfloat16(), torch.randn(24, 64, 32, 32).bfloat16(), torch.randn(24, 3, 32, 32).bfloat16()


def cpu_reference(dtype):
    net, x, img = model_and_input()
    net = net.to(dtype)
    y = net(x.to(dtype), img.to(dtype))
    loss = y.float().square().mean()
    loss.backward()
    out = {"loss": loss.detach().reshape(1), "y": y.detach()}
    out.update({n: p.grad for n, p in net.named_parameters()})
    return out


def run():
    net, x, img = model_and_input()
    net, x, img = net.to("xdna"), x.to("xdna"), img.to("xdna")
    out = {}
    for step in range(2):  # the second step runs with every stream built
        net.zero_grad(set_to_none=True)
        xdna_train.reset_mapped_cpu_stats()
        s0 = dict(xdna_train.allocator_stats())
        y = net(x, img)
        loss = y.float().square().mean()
        loss.backward()
        out["loss"] = loss.detach().cpu().reshape(1)
        out["y"] = y.detach().float().cpu()
        for n, p in net.named_parameters():
            out[n] = p.grad.float().cpu()
    s1 = xdna_train.allocator_stats()
    for k in ("conv3x3w_multi_runs", "conv3x3w_materialize_runs"):
        out[k] = torch.tensor([s1[k] - s0[k]])
    stats = xdna_train.mapped_cpu_stats()
    calls = lambda key: stats.get(key, {"calls": 0})["calls"]
    out["packs"] = torch.tensor([calls("npu_conv3x3w.pack")])
    out["src_rows"] = torch.tensor([calls("npu_conv3x3w.src_rows")])
    out["per_op"] = torch.tensor([calls("npu_conv3x3w.fwd.run") + calls("npu_conv3x3w.dx.run")])
    return out


got = run()
fp32, bf16 = cpu_reference(torch.float32), cpu_reference(torch.bfloat16)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


check("cat read from its sources (c)", got["src_rows"].item() >= 1, str(got["src_rows"].item()))
check("no per-op conv forward or dX (one-node plans)", got["per_op"].item() == 0, str(got["per_op"].item()))
check("no host pack of the cat", got["packs"].item() == 0, str(got["packs"].item()))
for name in fp32:
    ok, error, bound = npu_tolerance.within(got[name], bf16[name], fp32[name])
    check(f"{name} within the NPU tolerance of fp32", ok, f"{100 * error:.3f}% (bound {100 * bound:.3f}%)")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
