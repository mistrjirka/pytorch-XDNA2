#!/usr/bin/env python3
"""P2: a conv3x3w whose input is a channel cat (each source with its own lazy
BatchNorm + activation) reads each source directly (conv3x3w.py --srcs): the
cat is never packed.  Sources: an NPU conv's rows, a plain tensor's BatchNorm
(host-written raw rows, the core applies the BatchNorm) and a 3-channel image
(host rows of one partial chunk).  The conv is a one-node plan (its forward
and its dX chains read the sources); its dW checks the transformed cat.
TODO(step 7): the dW packs that cat on the host, as every planned dW input
is packed today (the per-op path's materialize dispatch is gone with it).

Results differ from the feature off (a child process, XDNA_CONV_PROLOGUE=0:
everything packed) by the core's bf16 BatchNorm scale.  The check is the
plan's tolerance: error vs an FP32 CPU run no worse than the feature off plus
one bf16 step.  A wrong source address, chunk order or prologue object gives
errors of tens of percent.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_multi_source.py
"""
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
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


def fp32_reference():
    net, x, img = model_and_input()
    net = net.float()
    y = net(x.float(), img.float())
    loss = y.square().mean()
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


if os.environ.get("_MULTI_CHILD"):
    torch.save(run(), os.environ["_MULTI_CHILD"])
    sys.exit(0)

# The reference child runs first: while this process holds NPU hardware
# contexts, a second process may not get its own.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "off.pt")
    env = dict(os.environ, XDNA_CONV_PROLOGUE="0", _MULTI_CHILD=path)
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


check("cat read from its sources (c)", got["src_rows"].item() >= 1, str(got["src_rows"].item()))
check("no per-op conv forward or dX (one-node plans)", got["per_op"].item() == 0, str(got["per_op"].item()))
check("off in the reference", ref["src_rows"].item() == 0, str(ref["src_rows"].item()))
check("fewer host packs", got["packs"].item() < ref["packs"].item(),
      f"{got['packs'].item()} vs {ref['packs'].item()}")
BF16_STEP = 2.0 ** -8
for name in fp32:
    e_on, e_off = rel(got[name], fp32[name]), rel(ref[name], fp32[name])
    check(f"{name} vs FP32 within feature off + 1 bf16 step", e_on <= e_off + BF16_STEP,
          f"{100 * e_on:.3f}% (off {100 * e_off:.3f}%)")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
