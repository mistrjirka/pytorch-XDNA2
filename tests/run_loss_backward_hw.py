#!/usr/bin/env python3
"""Hardware: loss backward ops the lazy graph records after the backward
began, on a forward value (lab04's L1 sgn of its difference and its
BCE-with-logits sigmoid of the logits). The grid's open forward submission is
then a later one, so each joins its producer's forward submission as a unary
export. Each loss gradient is checked against the graph's own forward value:
the NPU conv rounds differently from the CPU's (bfp16 operands), so a CPU
oracle flips sgn where o is near 0 (about 0.3 % of the values here), which
moves an L1 weight gradient by several percent.

Run: PYTHONPATH=<repo> python tests/run_loss_backward_hw.py
"""
import os

os.environ["XDNA_LAZY_GRAPH"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(64, 64, 3, padding=1)
        self.b = nn.Conv2d(64, 64, 3, padding=1)
        self.d = nn.Conv2d(64, 64, 3, padding=1)  # a second grid user: a later forward submission

    def forward(self, x, t, y, keep=False):
        oa, ob = self.a(x), self.b(x)
        if keep:
            oa.retain_grad()
            ob.retain_grad()
            self.kept = oa, ob
        l1 = (oa - t).abs().mean()
        bce = F.binary_cross_entropy_with_logits(ob, y)
        return l1 + bce + self.d(x).pow(2).mean()


def step(net, opt, x, t, y, keep=False):
    opt.zero_grad(set_to_none=True)
    loss = net(x, t, y, keep)
    loss.backward()
    opt.step()
    return loss.item()


torch.manual_seed(0)
gen = torch.Generator().manual_seed(1)
x = torch.randn(2, 64, 16, 16, generator=gen).bfloat16().to("xdna")
t = torch.randn(2, 64, 16, 16, generator=gen).bfloat16().to("xdna")
y = torch.rand(2, 64, 16, 16, generator=gen).round().bfloat16().to("xdna")
net = Net().to("xdna", torch.bfloat16)
opt = torch.optim.Adam(net.parameters(), lr=1e-4)
for _ in range(2):
    step(net, opt, x, t, y)

xdna_train.set_npu_mode(0)  # the plan of one captured step
with xdna_train.lazy_graph_capture() as nodes:
    step(net, opt, x, t, y)
xdna_train.set_npu_mode(2)
plan = _C.plan_step_graph(nodes)
joined = {op: where for _, op, where in plan["placement"] if op in ("aten::sgn.out", "aten::sigmoid.out")}
check("the backward's sgn and sigmoid join their producer's forward submission",
      len(joined) == 2 and all(w.endswith(" unary") for w in joined.values()), str(joined))

before = xdna_train.allocator_stats()["lazy_graph_chains"]
losses = [step(net, opt, x, t, y, keep=True) for _ in range(2)]
check("graph steps run chains", xdna_train.allocator_stats()["lazy_graph_chains"] > before)
oa, ob = net.kept
n = oa.numel()  # a power of two: 1 / n is exact in bf16
oa_v, ob_v = oa.detach().cpu().float(), ob.detach().cpu().float()
ga, gb = oa.grad.cpu().float(), ob.grad.cpu().float()
want_a = torch.sgn(oa_v - t.cpu().float()) / n
check("L1 gradient is sgn(o - t) / N of the graph's own o", torch.equal(ga, want_a),
      f"{int((ga != want_a).sum())} of {n} differ")
want_b = (torch.sigmoid(ob_v) - y.cpu().float()) / n
rel = float((gb - want_b).norm() / want_b.norm())
check("BCE gradient within 1 % of (sigmoid(o) - y) / N", rel <= 0.01, f"relative error {rel:.4f}")
check("losses finite", all(l == l and abs(l) != float("inf") for l in losses), str(losses))
print("ALL OK" if not failures else f"FAILED: {failures}")
