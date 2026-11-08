#!/usr/bin/env python3
"""Hardware: dropout is a recorded product, not an eager random op.

1. Under the same seed, the xdna output and mask equal CPU native_dropout's bit
   for bit (p 0.5 and 0.1, a scale inexact in bf16), and eval mode is a copy.
2. A training step with dropout between convs is one graph: the forward and
   its conv backward are in one flush (before, the eager dropout flushed the
   forward alone, and the planner could not plan the act copy the dW reads).

Run: PYTHONPATH=<repo> python tests/run_lazy_dropout.py
"""
import sys

import torch
import torch.nn as nn
import xdna_train

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


x = torch.randn(8, 64, 16, 16).bfloat16()
for p in (0.5, 0.1):
    torch.manual_seed(5)
    want, want_mask = torch.native_dropout(x, p, True)
    torch.manual_seed(5)
    got, got_mask = torch.native_dropout(x.to("xdna"), p, True)
    check(f"p {p}: output bit-equal to CPU", torch.equal(got.cpu().view(torch.int16), want.view(torch.int16)))
    check(f"p {p}: mask equal to CPU", torch.equal(got_mask.cpu(), want_mask))
got, mask = torch.native_dropout(x.to("xdna"), 0.5, False)
check("eval mode: a copy and an all-true mask", torch.equal(got.cpu(), x) and bool(mask.cpu().all()))

net = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Dropout(0.5),
                    nn.Conv2d(64, 64, 3, padding=1)).to("xdna", torch.bfloat16)
xd = x.to("xdna")
for _ in range(2):  # warm-up steps learn shapes
    net.zero_grad(set_to_none=True)
    loss = net(xd).float().square().mean()
    loss.backward()
    loss.item()
with xdna_train.lazy_graph_capture() as nodes:
    net.zero_grad(set_to_none=True)
    loss = net(xd).float().square().mean()
    loss.backward()
    loss.item()
ops = [n["op"] for n in nodes]
check("one graph holds the forward convs, the dropout product and the conv backwards",
      ops.count("aten::convolution_overrideable.") == 2 and "aten::mul.out" in ops
      and ops.count("aten::convolution_backward_overrideable.") == 2, str({o: ops.count(o) for o in sorted(set(ops))}))
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
