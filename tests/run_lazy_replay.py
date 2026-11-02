#!/usr/bin/env python3
"""Plan step 4, increment 4: replay.  A flush of a graph seen before reuses
its plan and its buffers in acquisition order (ReplayArena), so its
submissions' streams repeat and run as uploaded.  Checked on a residual
net trained with Adam (lr > 0: the weights change every step, the replayed
streams must read the new ones):
  * a graph's third flush on replays (its second fills the arena);
  * an output kept alive to the end (its buffer then may not be reused: the
    next step patches a fresh one, the one after replays again) still
    equals what it was at its step;
  * the final weights are as close to FP32 as the graph-off path's.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_replay.py
"""
import os
import subprocess
import sys
import tempfile

CHILD = os.environ.get("_REPLAY_CHILD")
os.environ["XDNA_LAZY_GRAPH"] = "0" if CHILD else "1"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
STEPS = 8
KEEP = (1, 5)  # steps whose output is kept
cv = lambda a, b: nn.Conv2d(a, b, 3, padding=1, bias=False)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.c1, self.c2, self.head = cv(128, 128), cv(128, 128), cv(128, 128), cv(128, 128)
        self.bn = nn.ModuleList(nn.BatchNorm2d(128) for _ in range(2))

    def forward(self, x):
        s = self.stem(x)
        r = self.bn[1](self.c2(F.leaky_relu(self.bn[0](self.c1(s)), 0.2)))
        return self.head(F.leaky_relu(r + s, 0.2))


def train(dev="xdna", dtype=torch.bfloat16):
    torch.manual_seed(0)
    net = Net().bfloat16()
    x = torch.randn(8, 128, 16, 16).bfloat16()
    net, x = net.to(dev, dtype), x.to(dev, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    kept, seen = [], []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        y = net(x)
        y.float().square().mean().backward()
        opt.step()
        if len(seen) + 1 in KEEP:
            kept.append(y)
        seen.append(y.detach().cpu().float())
    out = {n: p.detach().cpu().float() for n, p in net.named_parameters()}
    out["kept"] = [k.detach().cpu().float() for k in kept]
    out["seen"] = [seen[i - 1] for i in KEEP]
    return out


if CHILD:
    torch.save(train(), CHILD)
    sys.exit(0)

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item()


with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "off.pt")
    child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _REPLAY_CHILD=path), capture_output=True, text=True)
    if child.returncode != 0:
        print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
        sys.exit(1)
    ref = torch.load(path)
fp32 = train("cpu", torch.float32)
s0 = xdna_train.allocator_stats()
got = train()
s1 = xdna_train.allocator_stats()
runs = s1["lazy_graph_chains"] - s0["lazy_graph_chains"]
replays = s1["lazy_graph_chain_replays"] - s0["lazy_graph_chain_replays"]
# Steps 1-2 learn shapes, steps 3-4 are the graph's first and second
# flushes; 5-8 replay a forward and a backward submission each, but step 6's
# forward (step 5's output kept: a fresh output buffer).
check("submissions replayed", replays >= 7, f"{replays} of {runs} chains")
check("captured plans reused", s1["step_plan_cache_hits"] > s0["step_plan_cache_hits"])
for i, k, v in zip(KEEP, got["kept"], got["seen"]):
    check(f"step {i} output kept intact", torch.equal(k, v))
for k in ref:
    if k in ("kept", "seen"):
        continue
    e, e_ref = rel(got[k], fp32[k]), rel(ref[k], fp32[k])
    check(f"{k} after {STEPS} steps vs fp32", e <= 1.25 * e_ref + 0.002, f"chain {100 * e:.3f}% graph off {100 * e_ref:.3f}%")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
