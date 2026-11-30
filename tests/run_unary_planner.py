#!/usr/bin/env python3
"""Planner "unary" stages: tanh / sigmoid / clamp of a conv's output (or a
channel slice of it) join the conv's forward submission as exports of its
stream, and stay on the host with a reason where no export tile exists. No
NPU work: the planner only reads the captured graph.

Run: PYTHONPATH=<repo> python tests/run_unary_planner.py
"""
import os

os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ["XDNA_NPU_MODE"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
from xdna_train.device import _C  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Head(nn.Module):
    """lab04's output head shape: a conv block, then 64 -> 4 channels."""

    def __init__(self, heads, norm_out=False, norm_first=False, kernel=3):
        super().__init__()
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(64)
        self.out = nn.Conv2d(64, 4, kernel, padding=kernel // 2)
        self.n2 = nn.BatchNorm2d(4) if norm_out else None
        self.heads = heads
        self.norm_first = norm_first

    def forward(self, x):
        o = self.out(F.leaky_relu(self.n1(self.c1(x)), 0.2))
        values = [self.n2(o)] if self.n2 is not None and self.norm_first else []
        values += [head(o) for head in self.heads]
        if self.n2 is not None and not self.norm_first:
            values.append(self.n2(o))
        return sum(v.float().mean() for v in values)


def placements(heads, norm_out=False, norm_first=False, kernel=3, plan_too=False):
    torch.manual_seed(0)
    net = Head(heads, norm_out, norm_first, kernel).to("xdna", torch.bfloat16)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(2, 64, 16, 16).bfloat16().to("xdna")

    def step():
        opt.zero_grad(set_to_none=True)
        loss = net(x)
        loss.backward()
        opt.step()
        return loss.item()  # the recorded nodes run inside the capture

    step()  # first calls run eagerly (they learn the output shapes)
    with xdna_train.lazy_graph_capture() as nodes:
        step()
    plan = _C.plan_step_graph(nodes)
    # The backward seed's constant fill (a layout stage) has no inputs and
    # joins the first submission; it is not part of the head being checked.
    forward = [s.split("#")[0] for s in plan["submissions"][0]["stages"] if not s.startswith("layout#")]
    where = {op: w for _, op, w in plan["placement"]
             if op in ("aten::tanh.out", "aten::sigmoid.out", "aten::clamp.out", "aten::native_batch_norm.",
                       "aten::abs.out", "aten::sgn.out",
                       "aten::tanh_backward.grad_input", "aten::sigmoid_backward.grad_input")}
    why = [w for _, op, w in plan["placement"] if op in where and "batch_norm" not in op]
    return (forward, where, why, plan) if plan_too else (forward, where, why)


tanh_rgb = lambda o: torch.tanh(o[:, :3])
sigmoid_mask = lambda o: torch.sigmoid(o[:, 3:4])
clamp_all = lambda o: o.clamp(-0.5, 0.5)

forward, where, _ = placements([tanh_rgb, sigmoid_mask])
check("tanh and sigmoid slices export from the head conv",
      forward[-3:] == ["conv", "unary", "unary"] and
      all(w.endswith(" unary") for op, w in where.items() if op.endswith(".out")), str((forward, where)))
# Their backwards read the saved outputs: identity passes of the outside
# gradient with a derivative export.
check("tanh and sigmoid backwards run as NPU stages",
      all(where.get(op, "").endswith(" epi") for op in ("aten::tanh_backward.grad_input", "aten::sigmoid_backward.grad_input")),
      str(where))
forward, where, _ = placements([tanh_rgb, sigmoid_mask], kernel=1)
check("a 1x1 head conv (lab04's) exports tanh and sigmoid, backwards on the NPU",
      forward[-3:] == ["conv", "unary", "unary"] and
      all(w.endswith(" unary") for op, w in where.items() if op.endswith(".out")) and
      all(where.get(op, "").endswith(" epi") for op in ("aten::tanh_backward.grad_input", "aten::sigmoid_backward.grad_input")),
      str((forward, where)))
# A product of the two exports (lab04's mask blend: the 1-channel mask
# broadcasts into the 3 colour channels) is a combine stage of the same
# forward submission.
def blend(o):
    return torch.sigmoid(o[:, 3:4]) * torch.tanh(o[:, :3])


forward, _, _, plan = placements([blend], kernel=1, plan_too=True)
products = [w for _, op, w in plan["placement"] if op.startswith("aten::mul")]
check("a broadcast product of two exports joins their forward submission",
      forward[-3:] == ["unary", "unary", "add"] and any(w.endswith(" add") for w in products), str((forward, products)))
forward, _, _, plan = placements([lambda o: torch.tanh(o[:, :3]) - blend(o)], kernel=1, plan_too=True)
differences = [w for _, op, w in plan["placement"] if op.startswith("aten::sub")]
check("a difference of NPU stages joins their forward submission",
      # Count only the adds after the head conv's exports: with a 1x1 head the
      # LeakyReLU before it is also an add (copy stage for the 1x1 dW's X).
      forward[-1] == "add" and forward[forward.index("unary"):].count("add") == 2
      and any(w.endswith(" add") for w in differences),
      str((forward, differences)))
# Operations with a constant: x's prologue times ones, stages of the same
# submission (lab04's (t + 1) / 2 and 1 - mask).
_, _, _, plan = placements([lambda o: (torch.tanh(o[:, :3]) + 1) / 2, lambda o: 1 - torch.sigmoid(o[:, 3:4])],
                           kernel=1, plan_too=True)
scalars = {op: w for _, op, w in plan["placement"]
           if op in ("aten::add.Tensor", "aten::div.out", "aten::div.Tensor", "aten::sub.out", "aten::sub.Tensor",
                     "aten::rsub.Scalar") and "#0 add" in w}
check("operations with a constant join the forward submission", len(scalars) >= 3, str(
    [(op, w) for _, op, w in plan["placement"] if op.split(".")[0] in ("aten::add", "aten::div", "aten::sub", "aten::rsub")]))
# pow 2 (x times x), pow 1 and neg (x's prologue times ones), and a mean of a
# sum stage (its stream sums the channels): lab04's loss pieces.
# Keep this loss's two unary outputs within the producer packet.
def loss_pieces(o):
    t, m = torch.tanh(o[:, :3]), torch.sigmoid(o[:, 3:4])
    return (t ** 2).float().mean() + (-m).float().mean() + (t * t).mean().float()


_, _, _, plan = placements([loss_pieces], kernel=1, plan_too=True)
# The lazy graph records these after the backward (only loss.item() reads
# them): an engine-less submission a backward op opened must not ban them.
loss = [(op, w) for _, op, w in plan["placement"] if op.split(".")[0] in ("aten::pow", "aten::neg", "aten::mean")]
check("pow, neg and mean join the forward submission",
      any(op.startswith("aten::pow") and w.endswith(" add") for op, w in loss) and
      any(op.startswith("aten::neg") and w.endswith(" add") for op, w in loss) and
      any(op == "aten::mean." and w.endswith(" mean") for op, w in loss), str(loss))
# abs and sgn (an L1 loss): torch's abs resizes an empty output, which the
# lazy graph never records; the backend's abs must hand abs.out a sized one.
forward, where, _, plan = placements([lambda o: o.abs(), lambda o: torch.sgn(o)], plan_too=True)
signs = [w for _, op, w in plan["placement"] if op == "aten::sgn.out"]
check("abs and sgn export from the head conv", forward[-3:] == ["conv", "unary", "unary"] and
      where.get("aten::abs.out", "").endswith(" unary") and signs and signs[0].endswith(" unary"),
      str((forward, where, signs)))
# abs's backward (grad * sgn(o)) records its sgn after the backward starts:
# the planner (record order) sees o in an earlier submission, where no export
# tile exists. TODO(coverage): a unary of finished rows from another
# submission as a materialize-copy export; until then this sgn is host work.
check("abs's backward sgn names its host reason", len(signs) == 2 and
      signs[1] == "host: unary: input in another submission", str(signs))
forward, where, _ = placements([clamp_all])
check("a clamp of the whole conv output exports too", forward[-2:] == ["conv", "unary"], str((forward, where)))
_, _, why = placements([tanh_rgb, sigmoid_mask, clamp_all, lambda o: torch.tanh(o[:, 1:2])])
check("extra logical unary outputs remain NPU work for resource-aware materialization",
      sum(w.endswith(" unary") for w in why) == 4 and
      not any("its conv has 3 exports" in w for w in why), str(why))
# Statistics and exports are exclusive per stream: the first reader in graph
# order keeps the conv, the other runs on the host with its reason.
_, where, _ = placements([tanh_rgb], norm_out=True, norm_first=True)
check("a conv feeding a BatchNorm first keeps its statistics stream",
      where.get("aten::tanh.out") == "host: unary: its conv feeds a BatchNorm", str(where))
forward, where, _ = placements([tanh_rgb], norm_out=True)
check("a BatchNorm after an export of its conv stays on the host",
      forward[-2:] == ["conv", "unary"] and
      any(w == "host: BN: its conv has unary exports" for op, w in where.items() if "batch_norm" in op), str((forward, where)))
print("UNARY PLANNER OK" if not failures else f"UNARY PLANNER FAILED {failures}")
raise SystemExit(1 if failures else 0)
