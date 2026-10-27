#!/usr/bin/env python3
"""Lazy graph (XDNA_LAZY_GRAPH=1): recorded ops run through the eager kernels
when their bytes are needed, so every result must be bit-equal to the graph
off (a child process).  Also covers the hazards of deferring: a write to an
input after the op was recorded, views and in-place writes of deferred
outputs, outputs nobody reads, and BatchNorm's unannotated running-stat writes.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_graph.py
"""
import os
import subprocess
import sys
import tempfile

# The test is about the graph (also when the caller turned it off); the
# child process is the graph-off reference.
os.environ["XDNA_LAZY_GRAPH"] = "0" if os.environ.get("_LAZY_GRAPH_CHILD") else "1"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_CONV3X3W_DW_MIN_MACS", "0")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
DEV = "xdna"
# Bit-equality with the graph off: no chain execution (its BatchNorm rounds
# differently, tests/run_lazy_chain.py covers it).
from xdna_train.device import _C  # noqa: E402
_C.lazy_chain_exec(False)


class Net(nn.Module):
    """lab04-like: stride-2 convs, residual block, upsample, cat, BN + LeakyReLU."""

    def __init__(self):
        super().__init__()
        self.c0 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.n0 = nn.BatchNorm2d(64)
        self.c1 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(128)
        self.r1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.rn1 = nn.BatchNorm2d(128)
        self.r2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.rn2 = nn.BatchNorm2d(128)
        self.up = nn.Conv2d(128, 64, 3, padding=1, bias=False)
        self.un = nn.BatchNorm2d(64)
        self.out = nn.Conv2d(128, 3, 1)

    def forward(self, x):
        a = F.leaky_relu(self.n0(self.c0(x)), 0.2)
        b = F.leaky_relu(self.n1(self.c1(a)), 0.2)
        r = F.leaky_relu(self.rn1(self.r1(b)), 0.2)
        b = F.leaky_relu(self.rn2(self.r2(r)) + b, 0.2)
        u = F.leaky_relu(self.un(self.up(F.interpolate(b, scale_factor=2))), 0.2)
        return self.out(torch.cat([u, a], 1))


def train_state():
    torch.manual_seed(0)
    net = Net().to(DEV, torch.bfloat16)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(4, 64, 32, 32).bfloat16().to(DEV)
    y = torch.randn(4, 3, 32, 32).bfloat16().to(DEV)
    losses = []
    for _ in range(3):  # the third step runs with every stream built
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net(x).float(), y.float())
        loss.backward()
        opt.step()
        losses.append(loss.item())
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    state["losses"] = torch.tensor(losses)
    return state


if os.environ.get("_LAZY_GRAPH_CHILD"):
    torch.save(train_state(), os.environ["_LAZY_GRAPH_CHILD"])
    sys.exit(0)

# The graph-off reference runs first: while this process holds NPU hardware
# contexts, a second process may not get its own.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "eager.pt")
    env = dict(os.environ, XDNA_LAZY_GRAPH="0", _LAZY_GRAPH_CHILD=path)
    child = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    if child.returncode != 0:
        print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
        sys.exit(1)
    ref_state = torch.load(path)

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def stats():
    return xdna_train.allocator_stats()


torch.manual_seed(1)
a_cpu = torch.randn(8, 16).bfloat16()
b_cpu = torch.randn(8, 16).bfloat16()
a, b = a_cpu.to(DEV), b_cpu.to(DEV)

# The first call with new argument shapes runs eagerly and learns the output
# shapes; later calls are recorded.
_ = (a * 2 + b, a * 5)
s0 = stats()
c = a * 2 + b
s1 = stats()
check("pointwise ops are recorded", s1["lazy_graph_recorded"] - s0["lazy_graph_recorded"] >= 2,
      str(s1["lazy_graph_recorded"] - s0["lazy_graph_recorded"]))
check("nothing ran before the read", s1["lazy_graph_executed"] == s0["lazy_graph_executed"])
check("read gives the eager value", torch.equal(c.cpu(), a_cpu * 2 + b_cpu))

x_cpu = torch.randn(8, 16).bfloat16()
x = x_cpu.to(DEV)
y = x * 3
x.add_(1)  # the recorded mul must see the old x
check("write after read", torch.equal(y.cpu(), x_cpu * 3))
check("the write itself", torch.equal(x.cpu(), x_cpu + 1))

z = a + b
v = z[:, :4]
w = z.view(-1)
check("slice of a deferred output", torch.equal(v.cpu(), (a_cpu + b_cpu)[:, :4]))
check("view of a deferred output", torch.equal(w.cpu(), (a_cpu + b_cpu).view(-1)))

o = a - b
o.mul_(2)
check("in-place write to a deferred output", torch.equal(o.cpu(), (a_cpu - b_cpu) * 2))

o2 = a * b
o2v = o2[2:4]
o2v.zero_()  # through a view, before anything read o2
ref = a_cpu * b_cpu
ref[2:4] = 0
check("in-place write through a view", torch.equal(o2.cpu(), ref))

# The op must see its arguments as they were at the call, even if the caller's
# tensor object is rebound afterwards (Module.bfloat16() does param.data = ...).
for _ in range(2):  # the first call learns the shapes; the second is recorded
    src = x_cpu.to(DEV)
    dst = src.to(torch.bfloat16)
    src.data = dst
check("argument object rebound after the call", torch.equal(dst.cpu(), x_cpu.bfloat16()))

# Capture (the step 4 planner's input): the nodes that ran, in order, with the
# dataflow by storage id: a reader of s depends on the last node that output
# or wrote s.
with xdna_train.lazy_graph_capture() as nodes:
    p = a + b
    q = torch.empty_like(p)
    torch.mul(p, 3, out=q)
    q.add_(1)
    _ = q.cpu()
ops = [n["op"] for n in nodes]
ok = ops == ["aten::add.Tensor", "aten::mul.out", "aten::add_.Tensor"]
if ok:
    sp, sq = nodes[0]["out"][0]["s"], nodes[1]["args"][-1]["s"]
    ok = (nodes[1]["args"][0]["s"] == sp and nodes[1]["w"] == [len(nodes[1]["args"]) - 1]
          and nodes[2]["args"][0]["s"] == sq and nodes[2]["w"] == [0]
          and nodes[0]["args"][0]["sh"] == list(a.shape))
check("capture: ops, out= target and dataflow", ok, str(ops))

# Step 4 (c) matcher: a conv -> BatchNorm -> LeakyReLU -> conv run in one
# flush is one forward chain of the conv3x3w stage engines.
cm = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
                   nn.Conv2d(128, 128, 3, padding=1, bias=False)).to(DEV, torch.bfloat16)
xc = torch.randn(2, 128, 8, 8).bfloat16().to(DEV)
_ = cm(xc).cpu()  # first calls run eagerly (they learn the output shapes)
_C.lazy_chain_dry_run(True)
_ = cm(xc).cpu()
found = _C.lazy_chain_dry_run(False)
kinds = [[s.split("#")[0] for s in c.split()] for c in found]
check("matcher: conv-BN-act-conv is one chain", kinds == [["conv", "bn", "act", "conv"]], str(found))

d0 = stats()["lazy_graph_dropped"]
dead = a * 5
del dead
check("unread output is never computed", stats()["lazy_graph_dropped"] > d0)

bn = nn.BatchNorm2d(16).to(DEV, torch.bfloat16)
bn_cpu = nn.BatchNorm2d(16).bfloat16()
xb_cpu = torch.randn(4, 16, 8, 8).bfloat16()
_ = bn(xb_cpu.to(DEV))  # output never read: the running stats must still update
_ = bn_cpu(xb_cpu)
check("BatchNorm running mean updated without a read",
      torch.equal(bn.running_mean.cpu(), bn_cpu.running_mean),
      str((bn.running_mean.cpu().float() - bn_cpu.running_mean.float()).abs().max().item()))

xdna_train.reset_mapped_cpu_stats()
r0 = stats()
got = train_state()
r1 = stats()
for name in ref_state:
    check(f"training: {name} equals graph off", torch.equal(got[name], ref_state[name]))
delta = {k[len("lazy_graph_"):]: r1[k] - r0[k] for k in r1 if k.startswith("lazy_graph_")}
print("lazy graph, 3 training steps:", delta)
lg = xdna_train.lazy_graph_stats()
top = lambda d: sorted(d.items(), key=lambda kv: -kv[1])[:12]
print("eager ops:", top(lg["eager"]))
print("flush triggers:", top(lg["flush"]))
check("training ops were recorded", delta["recorded"] > 100, str(delta["recorded"]))
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
