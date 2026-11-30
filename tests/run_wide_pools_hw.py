#!/usr/bin/env python3
"""Hardware: max pools over several 128-channel blocks and wide inputs.

vgg11_128's pools run on 256/512 channels and on a 128-wide grid. A 2x2
stride-2 pool reads the split's half grid, so a full grid up to 128 wide
fits one window row. Each block gets its own split run and max streams
forward, and its own selects and merge backward. A pool whose only reader
is the host (vgg's last pool before the adaptive average) still runs on
the NPU.

Checks per case:
- the captured plan places the pool and its backward on the NPU;
- the conv after the pool reads the pool rows in place: per step the only
  dW host packs are c0's X (the image) and c1's dY (the loss gradient);
- gradients match CPU fp32 within the NPU bound.

Run: PYTHONPATH=<repo> python tests/run_wide_pools_hw.py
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
_C = xdna_train.device._C
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Pooled(nn.Module):
    def __init__(self, c, bn):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b0 = nn.BatchNorm2d(c) if bn else nn.Identity()
        self.pool = nn.MaxPool2d(2)
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)

    def forward(self, x):
        return self.c1(self.pool(torch.relu(self.b0(self.c0(x)))))


class LastPool(nn.Module):
    """vgg's tail: conv, ReLU, pool, then only host readers."""

    def __init__(self, c):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(self.pool(torch.relu(self.c0(x))), 1)


CASES = {
    "C 256 BN": (lambda: Pooled(256, True), (8, 256, 16, 16)),
    "C 256 no BN": (lambda: Pooled(256, False), (8, 256, 16, 16)),
    "C 64 width 128": (lambda: Pooled(64, False), (4, 64, 128, 128)),
    "C 512 last pool": (lambda: LastPool(512), (8, 512, 8, 8)),
}


def run(make, x, t, dev, dtype, steps, count=False):
    torch.manual_seed(0)
    m = make().to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    packs = 0
    for step in range(steps):
        if count and step == steps - 1:
            xdna_train.device.reset_mapped_cpu_stats()
        m.zero_grad(set_to_none=True)
        loss = (m(xd).float() * td.float()).sum()
        loss.backward()
        loss.item()  # read as training does: an unread loss leaves dead forward work
        g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    if count:
        packs = xdna_train.device.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {"calls": 0})["calls"]
    return g, packs


def planned_pools(make, x, t):
    """Plan of one captured step (NPU mode 0: nodes in record order)."""
    xdna_train.set_npu_mode(0)
    try:
        torch.manual_seed(0)
        m = make().to("xdna", torch.bfloat16)
        xd, td = x.to("xdna", torch.bfloat16), t.to("xdna", torch.bfloat16)
        (m(xd).float() * td.float()).sum().backward()  # learn shapes first
        m.zero_grad(set_to_none=True)
        with xdna_train.lazy_graph_capture() as graph:
            loss = (m(xd).float() * td.float()).sum()
            loss.backward()
            loss.item()
        plan = _C.plan_step_graph(graph)
    finally:
        xdna_train.set_npu_mode(2)
    return [(op, where) for _, op, where in plan["placement"] if "max_pool2d" in op]


for name, (make, shape) in CASES.items():
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out_shape = make()(x).shape
    t = torch.randn(*out_shape, generator=torch.Generator().manual_seed(2))
    pools = planned_pools(make, x, t)
    check(f"{name}: pool and its backward planned on the NPU",
          len(pools) == 2 and all(not where.startswith("host") for _, where in pools), str(pools))
    g, packs = run(make, x, t, "xdna", torch.bfloat16, 3, count=True)
    if isinstance(make(), Pooled):
        check(f"{name}: dW host packs per step: c0's X and c1's loss gradient only", packs == 2, str(packs))
    b, _ = run(make, x, t, "cpu", torch.bfloat16, 1)
    f, _ = run(make, x, t, "cpu", torch.float32, 1)
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
