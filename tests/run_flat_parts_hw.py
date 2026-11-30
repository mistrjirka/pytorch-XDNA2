#!/usr/bin/env python3
"""Hardware: a perceptual loss over a flat cat of feature maps of two grids
(lab04's VGG loss: f.clone().view(B, -1) per layer, cat dim 1, then
(fx - ft).pow(2).mean()). The lazy graph records its elementwise chain and
the backward's once per part (flat_parts.inc), so no 2-D elementwise node is
left, the part ops plan as NPU stages, and the conv backward reads its part
of the gradient as a 4-D tensor. The flat values themselves stay correct for
any other reader (a host read of fx - ft). Losses and gradients against CPU
fp32 from the same bf16 weights.

Run: PYTHONPATH=<repo> python tests/run_flat_parts_hw.py
"""
import copy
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


class Features(nn.Module):
    """Two feature maps, 64 channels at 16x16 and 128 at 8x8 (two grids)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(64, 64, 3, padding=1)
        self.b = nn.Conv2d(64, 128, 3, padding=1)

    def forward(self, x):
        y = self.a(x)
        f1 = y.clone()
        z = self.b(F.max_pool2d(F.relu(y), 2))
        f2 = z.clone()
        return torch.cat([f1.view(x.shape[0], -1), f2.view(x.shape[0], -1)], 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(64, 64, 3, padding=1)
        self.f = Features()
        for p in self.f.parameters():
            p.requires_grad_(False)

    def forward(self, x, t):
        fx = self.f(self.c(x))
        with torch.no_grad():
            ft = self.f(t)
        return (fx - ft).pow(2).mean()


def step(net, opt, x, t):
    opt.zero_grad(set_to_none=True)
    loss = net(x, t)
    loss.backward()
    opt.step()
    return loss.item()


torch.manual_seed(0)
x = torch.rand(2, 64, 16, 16, generator=torch.Generator().manual_seed(1)).bfloat16()
t = torch.rand(2, 64, 16, 16, generator=torch.Generator().manual_seed(2)).bfloat16()
net = Net().to("xdna", torch.bfloat16)
opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
# Two eager steps: the 2-D shapes, then the part shapes, are learned once.
for _ in range(2):
    step(net, opt, x.to("xdna"), t.to("xdna"))

xdna_train.set_npu_mode(0)  # the plan of one captured step (chains would reorder nodes)
with xdna_train.lazy_graph_capture() as nodes:
    step(net, opt, x.to("xdna"), t.to("xdna"))
xdna_train.set_npu_mode(2)
plan = _C.plan_step_graph(nodes)
by_seq = {n["seq"]: n for n in nodes}
elementwise = ("aten::sub.out", "aten::pow.Tensor_Scalar_out", "aten::mul.out", "aten::div.out")
flat = [n["op"] for n in nodes if n["op"] in elementwise and any(
    isinstance(a, dict) and len(a.get("sh", [])) == 2 for a in n["args"][:2])]
check("no 2-D elementwise node is left", not flat, str(flat))
staged = [op for seq, op, where in plan["placement"]
          if op in elementwise and len(by_seq[seq]["args"][0].get("sh", [])) == 4 and not where.startswith("host")]
# Forward: sub and x * x per part; backward: pow(d, 1) and * 2 per part.
check("the per-part elementwise ops are NPU stages", len(staged) >= 8, str(staged))
# The mean: each part's fp32 sum, on the NPU from the part's x * x stream
# (the 128-channel part's stream sums its two 64-channel planes).
sums = {tuple(by_seq[seq]["args"][0]["sh"]): where for seq, op, where in plan["placement"] if op == "aten::sum."}
check("both parts' fp32 sums are NPU stages",
      all(sums.get(s, "").endswith(" mean") for s in ((2, 64, 16, 16), (2, 128, 8, 8))), str(sums))
conv_dy = [by_seq[seq]["args"][0]["sh"] for seq, op, _ in plan["placement"]
           if op == "aten::convolution_backward_overrideable." and by_seq[seq]["args"][1]["sh"] == [2, 64, 8, 8]]
check("the conv backward reads its gradient part as a 4-D tensor", conv_dy == [[2, 128, 8, 8]], str(conv_dy))
# The backward's uniform x part products (after the host finished the
# uniform) run alone in their submissions, on the NPU.
products = [where for seq, op, where in plan["placement"] if op == "aten::mul.out"
            and all(len(by_seq[seq]["args"][a].get("sh", [])) == 4 for a in (0, 1))]
check("the backward's part products are NPU stages", len(products) == 2 and all(w.endswith(" add") for w in products),
      str(products))
# Its dX (dY the finished part gradient) is a Dx stage: only the max pool
# backward reads it, whose epilogue takes the rows as a finished tensor.
conv_b = [where for seq, op, where in plan["placement"]
          if op == "aten::convolution_backward_overrideable." and by_seq[seq]["args"][1]["sh"] == [2, 64, 8, 8]]
check("conv b's dX of the finished part gradient is a Dx stage", conv_b and conv_b[0].endswith(" dx"), str(conv_b))
# Conv a's dY sums the first part's gradient (the clone) and the relu path's:
# an identity sum stage (add_ on the host only if read), then conv a's dX of it.
conv_a = [where for seq, op, where in plan["placement"] if op == "aten::convolution_backward_overrideable."
          and by_seq[seq]["args"][1]["sh"] == [2, 64, 16, 16] and by_seq[seq]["args"][9][0]]
check("conv a's dX of the summed gradient is a Dx stage", len(conv_a) == 1 and conv_a[0].endswith(" dx"), str(conv_a))

# A uniform 2-D write must remain observable through aliases and ordered with
# readers on either side of it, even though flat consumers use its scalar.
with torch.no_grad():
    seed = torch.tensor(3.0, dtype=torch.bfloat16, device="xdna")
    divisor = torch.tensor(7, dtype=torch.long)
    dst = torch.full((2, 32), 2.0, dtype=torch.bfloat16, device="xdna")
    alias = dst.view(-1)
    before_write = dst.clone()
    torch.div(seed.expand_as(dst), divisor, out=dst)
    after_write = dst.clone()
    dst.fill_(5)
    expected = torch.div(torch.tensor(3.0, dtype=torch.bfloat16), divisor)
    check("uniform write preserves prior and subsequent readers and aliases",
          torch.equal(before_write.cpu(), torch.full((2, 32), 2.0, dtype=torch.bfloat16))
          and torch.equal(after_write.cpu(), expected.expand(2, 32))
          and torch.equal(alias.cpu(), torch.full((64,), 5.0, dtype=torch.bfloat16)))
    xdna_train.synchronize()
    prior = xdna_train.allocator_stats()['lazy_materialized']
    torch.div(seed.expand_as(dst), divisor, out=dst)
    xdna_train.synchronize()
    check("synchronize does not materialize the unread broadcast",
          xdna_train.allocator_stats()['lazy_materialized'] == prior)
    check("uniform write is visible to external alias reader",
          torch.equal(alias.cpu(), expected.expand(64)))

# A host read of a flat result (outside the rewritten ops): the assembled parts.
with torch.no_grad():
    fx, ft = net.f(net.c(x.to("xdna"))), net.f(t.to("xdna"))
    d = fx - ft
    got = d.cpu()
    want = fx.cpu() - ft.cpu()
check("a flat result read by the host equals its parts", torch.equal(got, want),
      f"max diff {float((got.float() - want.float()).abs().max())}")

# The first graph steps after an eager one: the part ops are recorded while
# readers of a part's view still learn their shapes eagerly. Those readers
# run on the part itself (an eager read of the view gave a zero gradient).
# Small host-placed parts (3 -> 8 -> 8 channels at 8x8, run_regions_contract's
# loss): the readers fell back to the eager view.
fresh = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, 8, 3, padding=1)).to("xdna", torch.bfloat16)
for p in fresh.parameters():
    p.requires_grad_(False)


def small_features(v):
    y0 = fresh[0](v)
    return torch.cat([y0.reshape(v.shape[0], -1), fresh[1](y0).reshape(v.shape[0], -1)], 1)


small = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(5)).bfloat16()
small_target = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(3)).bfloat16()
input_grads = []
for _ in range(3):
    xi = small.to("xdna").requires_grad_()
    with torch.no_grad():
        target = small_features(small_target.to("xdna"))
    (small_features(xi) - target).pow(2).mean().backward()
    input_grads.append(xi.grad.cpu().float())
check("input gradients of the first graph steps equal the eager step's",
      all(float((g - input_grads[0]).norm() / input_grads[0].norm()) < 0.05 for g in input_grads[1:]),
      str([float(g.abs().max()) for g in input_grads]))

reference = Net()
reference.load_state_dict({k: v.cpu().float() for k, v in net.state_dict().items()})
reference_opt = torch.optim.Adam([p for p in reference.parameters() if p.requires_grad], lr=1e-4)
state = copy.deepcopy(opt.state_dict())
reference_opt.load_state_dict({"param_groups": state["param_groups"], "state": {
    i: {key: value.cpu().float() for key, value in entry.items()} for i, entry in state["state"].items()}})
keys = ("lazy_graph_chains", "lazy_graph_chain_stages")
before = xdna_train.allocator_stats()
losses = [step(net, opt, x.to("xdna"), t.to("xdna")) for _ in range(2)]
after = xdna_train.allocator_stats()
# Per step: 2 forward chains, the 2 product chains (a chain opened by an
# elementwise stage takes its grid from it), 2 backward chains.
check("graph steps run chains", after[keys[0]] - before[keys[0]] >= 12, str([after[k] - before[k] for k in keys]))
expected = [step(reference, reference_opt, x.float(), t.float()) for _ in range(2)]
check("losses within 1 % of CPU fp32", all(abs(a - b) <= 0.01 * abs(b) for a, b in zip(losses, expected)),
      f"{losses} vs {expected}")
grads = {n: p.grad.cpu().float() for n, p in net.named_parameters() if p.grad is not None}
for n, p in reference.named_parameters():
    if p.grad is None:
        continue
    rel = float((grads[n] - p.grad).norm() / p.grad.norm().clamp_min(1e-12))
    check(f"{n} gradient within 5 % of CPU fp32", rel <= 0.05, f"relative error {rel:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
raise SystemExit(1 if failures else 0)
