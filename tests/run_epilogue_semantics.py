#!/usr/bin/env python3
"""Hardware: the act-backward epilogue (conv3x3w epilogue_half) of a chain.

1. A NaN pre-activation of a LeakyReLU takes the slope branch, as torch's
   leaky_relu_backward. A BatchNorm bias NaN in channel 0 makes z NaN there.
   The BatchNorm and first conv gradients stay finite in torch, so they must
   match CPU fp32 in channel 0 too, and the second conv's NaN pattern must
   equal CPU's. (TODO: ReLU, whose backward passes a NaN's gradient:
   conv3x3w_kernel.cc epilogue_half.)
2. The epilogue stores g masked to the valid pixels, so its rows are
   zero-padded and a dW reads them as dY in place. In conv -> ReLU -> conv ->
   ReLU -> conv only the first conv's X (the input image) and the last conv's
   dY (the loss gradient) are host packs; the gradients match CPU fp32.

Run: PYTHONPATH=<repo> python tests/run_epilogue_semantics.py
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


def grads(net, x, t, dev, dtype, steps):
    m = net().to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for _ in range(steps):
        m.zero_grad(set_to_none=True)
        (m(xd).float() * td.float()).sum().backward()
    return {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}


def nan_net(act):
    def make():
        torch.manual_seed(0)
        net = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), act(),
                            nn.Conv2d(64, 64, 3, padding=1, bias=False))
        with torch.no_grad():
            net[1].bias[0] = float("nan")
        return net
    return make


x = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(1))
t = torch.randn(8, 64, 16, 16, generator=torch.Generator().manual_seed(2))
for act, name in ((lambda: nn.LeakyReLU(0.2), "LeakyReLU"),):
    before = xdna_train.allocator_stats()["lazy_graph_backward_chains"]
    g = grads(nan_net(act), x, t, "xdna", torch.bfloat16, 3)
    chains = xdna_train.allocator_stats()["lazy_graph_backward_chains"] - before
    b = grads(nan_net(act), x, t, "cpu", torch.bfloat16, 1)
    f = grads(nan_net(act), x, t, "cpu", torch.float32, 1)
    # zero_grad(set_to_none) drops steps 1-2's gradients unread, so their
    # backward is dead work the graph never runs: only the read step's runs.
    check(f"{name}: the read step's backward ran as an NPU chain", chains >= 1, str(chains))
    for n in ("0.weight", "1.weight", "1.bias"):
        finite = bool(torch.isfinite(f[n]).all())
        ok, err, bound = within(g[n], b[n], f[n]) if finite else (False, 0.0, 0.0)
        check(f"{name}: {n} (finite in torch) within the NPU bound", finite and ok, f"{err:.4f} <= {bound:.4f}")
    check(f"{name}: 3.weight NaN pattern equals CPU's", torch.equal(torch.isnan(g["3.weight"]), torch.isnan(f["3.weight"])),
          f"NPU {int(torch.isnan(g['3.weight']).sum())} CPU {int(torch.isnan(f['3.weight']).sum())} NaN")


def relu_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.ReLU(),
                         nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.ReLU(),
                         nn.Conv2d(64, 64, 3, padding=1, bias=False))


torch.manual_seed(0)
net = relu_net().to("xdna", torch.bfloat16)
xd, td = x.to("xdna", torch.bfloat16), t.to("xdna", torch.bfloat16)
for step in range(3):
    if step == 2:
        xdna_train.device.reset_mapped_cpu_stats()
    net.zero_grad(set_to_none=True)
    (net(xd).float() * td.float()).sum().backward()
    g = {n: p.grad.cpu().float() for n, p in net.named_parameters()}
packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
check("dW host packs per step: conv 0's X and conv 4's dY only", packs == 2, str(packs))
b = grads(relu_net, x, t, "cpu", torch.bfloat16, 1)
f = grads(relu_net, x, t, "cpu", torch.float32, 1)
for n in g:
    ok, err, bound = within(g[n], b[n], f[n])
    check(f"{n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
