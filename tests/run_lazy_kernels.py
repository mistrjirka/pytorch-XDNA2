#!/usr/bin/env python3
"""Plan step 4: convs of other kernel sizes in the chains.  A KxK conv of an
outside input with few channels (a 7x7 / 9x9 stem) is a 1x1 conv of its
im2col at the output grid (host rows, as any outside input).  Checked as
tests/run_lazy_chain.py: the chains ran, and every result is as close to FP32
as the graph-off path.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_kernels.py
"""
import os
import subprocess
import sys
import tempfile

CHILD = os.environ.get("_KERN_CHILD")
os.environ["XDNA_LAZY_GRAPH"] = "0" if CHILD else "1"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
STEPS = 3
cv = lambda a, b: nn.Conv2d(a, b, 3, padding=1, bias=False)
act = lambda v: F.leaky_relu(v, 0.2)


class Resnet(nn.Module):
    """resnet18's stem: 7x7 stride 2 pad 3, BN, ReLU (its 3x3 s2 max pool
    is not a stage yet), then a 3x3 conv."""

    def __init__(self):
        super().__init__()
        self.stem, self.conv1, self.conv2 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), cv(64, 64), cv(64, 64)
        self.bn = nn.ModuleList(nn.BatchNorm2d(64) for _ in range(2))

    def forward(self, x):
        a = F.relu(self.bn[0](self.stem(x)))
        return self.conv2(F.relu(self.bn[1](self.conv1(a))))


class Style(nn.Module):
    """A style-transfer stem: 9x9 pad 4 with bias, BN, LeakyReLU, a 3x3 conv."""

    def __init__(self):
        super().__init__()
        self.stem, self.conv1 = nn.Conv2d(3, 64, 9, 1, 4), cv(64, 128)
        self.bn = nn.BatchNorm2d(64)

    def forward(self, x):
        return self.conv1(act(self.bn(self.stem(x))))


NETS = {"resnet": (Resnet, (8, 3, 32, 32)), "style": (Style, (8, 3, 16, 16))}


def train(name, dev="xdna", dtype=torch.bfloat16):
    torch.manual_seed(0)
    cls, shape = NETS[name]
    net = cls().bfloat16()
    for m in net.modules():  # away from the init (gamma 1, beta 0)
        if isinstance(m, nn.BatchNorm2d):
            m.weight.data = (torch.randn(m.num_features) * 0.3 + 1).bfloat16()
            m.bias.data = (torch.randn(m.num_features) * 0.3).bfloat16()
    x = torch.randn(*shape).bfloat16()
    net, x = net.to(dev, dtype), x.to(dev, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=0.0)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        y = net(x)
        loss = y.float().square().mean()
        loss.backward()
        out = {"y": y.detach().cpu().float()}
        out.update({n: p.grad.cpu().float() for n, p in net.named_parameters()})
        opt.step()
        loss.item()
    return out


if CHILD:
    torch.save(train(os.environ["_KERN_NET"]), CHILD)
    sys.exit(0)

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item()


# Per steady step (steps 2, 3): forward chains, backward chains, stages.
# resnet: stem + BN + ReLU + conv1 + BN + ReLU + conv2 (7); backward: the
# last conv's act and BN (2) up to the stem (its dW per op), 4 stages.
# style: stem + BN + act + conv1 (4); backward: the act's stage + BN (2).
MIN = {"resnet": (1, 1, 9), "style": (1, 1, 5)}
for name in NETS:
    # The reference first: while this process holds NPU contexts, a second
    # process may not get its own.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "off.pt")
        child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _KERN_CHILD=path, _KERN_NET=name),
                               capture_output=True, text=True)
        if child.returncode != 0:
            print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
            sys.exit(1)
        ref = torch.load(path)
    fp32 = train(name, "cpu", torch.float32)
    s0 = xdna_train.allocator_stats()
    got = train(name)
    s1 = xdna_train.allocator_stats()
    d = {k: s1[k] - s0[k] for k in ("lazy_graph_chains", "lazy_graph_backward_chains", "lazy_graph_chain_stages")}
    fwd, bwd, stages = d["lazy_graph_chains"] - d["lazy_graph_backward_chains"], d["lazy_graph_backward_chains"], d[
        "lazy_graph_chain_stages"]
    f_min, b_min, s_min = MIN[name]
    # Step 1 records ops while it learns their shapes: partial chains may run.
    check(f"{name}: chains ran", fwd >= f_min * (STEPS - 1) and bwd >= b_min * (STEPS - 1) and stages >= s_min * (STEPS - 1),
          f"{fwd} forward, {bwd} backward, {stages} stages")
    for k in ref:
        if fp32[k].abs().max() < 1e-6:
            continue
        e, e_ref = rel(got[k], fp32[k]), rel(ref[k], fp32[k])
        check(f"{name}: {k} vs fp32", e <= 1.25 * e_ref + (0.005 if k == "y" else 0.02),
              f"chain {100 * e:.2f}% graph off {100 * e_ref:.2f}%")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
