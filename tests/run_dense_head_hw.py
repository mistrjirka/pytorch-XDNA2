#!/usr/bin/env python3
"""Hardware: nn.Linear runs as a 1x1 convolution on the NPU.

xdna_train.dense_layers routes a bf16 `aten::linear` to a 1x1 convolution of
the [B, K, 1, 1] view of its input, so the Linear and its backward (dX, dW,
dB) are conv engine stages. Checks per case:
- the captured plan places the Linear's forward and its dX on the NPU;
- gradients and outputs match CPU fp32 within the NPU bound;
- a 3-D input [B, T, K] and an fp32 Linear (the composite path) stay correct.

Run: PYTHONPATH=<repo> python tests/run_dense_head_hw.py
"""
import argparse
import os
import sys

os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"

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


class Head(nn.Module):
    """A ResNet-style classifier tail: conv, ReLU, global mean, Linear."""

    def __init__(self, c, k, n):
        super().__init__()
        self.c0 = nn.Conv2d(c, k, 3, padding=1, bias=False)
        self.fc = nn.Linear(k, n)

    def forward(self, x):
        return self.fc(torch.relu(self.c0(x)).mean((2, 3)))


class Sequence(nn.Module):
    """Two Linears of a [B, T, K] input (token features): the second one's
    input needs a gradient, so its backward has a dX."""

    def __init__(self, k, n):
        super().__init__()
        self.fc0 = nn.Linear(k, k)
        self.fc = nn.Linear(k, n)

    def forward(self, x):
        return self.fc(torch.relu(self.fc0(x)))


class Flatten(nn.Module):
    """A VGG-style classifier: conv, ReLU, flatten, two wide Linears."""

    def __init__(self, c, k, n):
        super().__init__()
        self.c0 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.fc0 = nn.Linear(c * 16, k)
        self.fc = nn.Linear(k, n)

    def forward(self, x):
        return self.fc(torch.relu(self.fc0(torch.relu(self.c0(x)).flatten(1))))


CASES = {
    "head 128 -> 100": (lambda: Head(64, 128, 100), (32, 64, 4, 4)),
    "head 512 -> 10": (lambda: Head(64, 512, 10), (16, 64, 2, 2)),
    "sequence 3-D 96 -> 64": (lambda: Sequence(96, 64), (4, 6, 96)),
    "flatten 2048 -> 1024 -> 100": (lambda: Flatten(128, 1024, 100), (8, 128, 4, 4)),
}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case", choices=tuple(CASES), action="append")
parser.add_argument("--steps", type=int, default=3, choices=range(1, 4))
args = parser.parse_args()


def loss_of(y, t):
    return (y.float() * t.float()).sum()


def run(make, x, t, dev, dtype, steps):
    torch.manual_seed(0)
    m = make().to(dev, dtype)
    xd, td = x.to(dev, dtype), t.to(dev, dtype)
    for _ in range(steps):
        m.zero_grad(set_to_none=True)
        y = m(xd)
        loss = loss_of(y, td)
        loss.backward()
        loss.item()
    g = {n: p.grad.cpu().float() for n, p in m.named_parameters() if p.grad is not None}
    return y.detach().cpu().float(), g


def placed(make, x, t):
    """Placement of the Linear's convolution nodes in a captured step."""
    xdna_train.set_npu_mode(0)
    try:
        torch.manual_seed(0)
        m = make().to("xdna", torch.bfloat16)
        xd, td = x.to("xdna", torch.bfloat16), t.to("xdna", torch.bfloat16)
        loss_of(m(xd), td).backward()  # learn shapes first
        m.zero_grad(set_to_none=True)
        with xdna_train.lazy_graph_capture() as graph:
            loss = loss_of(m(xd), td)
            loss.backward()
            loss.item()
        plan = _C.plan_step_graph(graph)
    finally:
        xdna_train.set_npu_mode(2)
    if isinstance(m, Head):
        for operation in ("xdna::_fold_pixels.", "xdna::_broadcast_pixels.out", "aten::threshold_backward."):
            locations = [where for _, op, where in plan["placement"] if op == operation]
            assert locations and all(not where.startswith("host") for where in locations), (operation, plan)
    # The Linear is the last forward convolution and the first backward one.
    convs = [(op, where) for _, op, where in plan["placement"] if "convolution" in op]
    fwd = [w for op, w in convs if op == "aten::convolution_overrideable."]
    bwd = [w for op, w in convs if op == "aten::convolution_backward_overrideable."]
    return fwd[-1], bwd[0]


for name, (make, shape) in CASES.items():
    if args.case and name not in args.case:
        continue
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out_shape = make()(x).shape
    t = torch.randn(*out_shape, generator=torch.Generator().manual_seed(2))
    fwd, bwd = placed(make, x, t)
    check(f"{name}: Linear forward on the NPU", not fwd.startswith("host"), fwd)
    check(f"{name}: Linear dX on the NPU", not bwd.startswith("host"), bwd)
    _C.record_program_streams(True)
    xdna_train.reset_mapped_cpu_stats()
    try:
        y, g = run(make, x, t, "xdna", torch.bfloat16, args.steps)
    finally:
        records = _C.record_program_streams(False)
    if isinstance(make(), Head):
        streams = [stream for record in records for stream in record["streams"]]
        check(f"{name}: activation gradient on the NPU", any(stream.get("selectors", {}).get("epilogue") for stream in streams))
        if args.steps == 1:
            packs = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {}).get("calls", 0)
            check(f"{name}: dW packs only external image and loss gradient", packs == 2, str(packs))
    yb, b = run(make, x, t, "cpu", torch.bfloat16, 1)
    yf, f = run(make, x, t, "cpu", torch.float32, 1)
    ok, err, bound = within(y, yb, yf)
    check(f"{name}: output within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")
    for n in g:
        ok, err, bound = within(g[n], b[n], f[n])
        check(f"{name}: {n} gradient within the NPU bound", ok, f"{err:.4f} <= {bound:.4f}")

if args.case:
    print("ALL OK" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)

# Dropout between Linears (recorded products on 4-D views): its output and
# the gradient reaching its input bit-equal to the CPU bf16 kernels with the
# same seed (the mask is drawn as the CPU kernel draws it).
def bits(t):
    return t.detach().cpu().contiguous().view(torch.int16)


for step in range(2):
    torch.manual_seed(4)
    fc = nn.Linear(256, 512).to("xdna", torch.bfloat16)
    x = torch.randn(8, 256, generator=torch.Generator().manual_seed(5)).to("xdna", torch.bfloat16)
    g = torch.randn(8, 512, generator=torch.Generator().manual_seed(7 + step)).to(torch.bfloat16)
    h = torch.relu(fc(x))
    h.retain_grad()
    hc = h.detach().cpu().requires_grad_(True)
    torch.manual_seed(6 + step)
    y = nn.functional.dropout(h, 0.5)
    y.backward(g.to("xdna"))
    torch.manual_seed(6 + step)
    yc = nn.functional.dropout(hc, 0.5)
    yc.backward(g)
    check(f"dropout step {step}: output bit-equal to CPU", torch.equal(bits(y), bits(yc)))
    # Values, not bits: a dropped gradient of a negative g is -0 on the CPU
    # and +0 here (the open signed-zero TODO in docs/combine_engine.md).
    check(f"dropout step {step}: input gradient equal to CPU", torch.equal(h.grad.cpu(), hc.grad))

# fp32 keeps the composite decomposition (addmm / matmul): exact vs CPU.
torch.manual_seed(3)
fc = nn.Linear(24, 8)
x = torch.randn(5, 24)
ref = fc(x)
got = fc.to("xdna")(x.to("xdna")).cpu()
check("fp32 Linear: composite path equals CPU", torch.equal(got, ref),
      f"{(got - ref).abs().max().item():.3g}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
