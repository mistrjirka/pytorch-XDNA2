#!/usr/bin/env python3
"""Planner: a contiguous clone is its input's value. lab04's ResNet block
keeps its input as `x_in = x.clone()` and adds it after two conv-BN pairs.
That residual add must place exactly as the same block without the clone (a
skip sum of the forward submission), and its backward the same way. No NPU
work: the planner only reads the captured graph.

Run: PYTHONPATH=<repo> python tests/run_clone_planner.py
"""
import os

if __name__ == "__main__":  # run_clone_residual_hw.py imports Block on the NPU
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


class Block(nn.Module):
    """lab04's ResNetBlock behind a conv-BN-act stem (so x is a stage result)."""

    def __init__(self, keep):
        super().__init__()
        self.stem = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.n0 = nn.BatchNorm2d(128)
        self.conv1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(128)
        self.keep = keep

    def forward(self, x):
        x = F.leaky_relu(self.n0(self.stem(x)), 0.2)
        x_in = self.keep(x)
        x = F.leaky_relu(self.norm1(self.conv1(x)), 0.2)
        x = self.norm2(self.conv2(x))
        return F.leaky_relu(x + x_in, 0.2).float().mean()


def plan_of(keep):
    torch.manual_seed(0)
    net = Block(keep).to("xdna", torch.bfloat16)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.randn(2, 64, 16, 16).bfloat16().to("xdna")

    def step():
        opt.zero_grad(set_to_none=True)
        loss = net(x)
        loss.backward()
        opt.step()
        return loss.item()

    step()  # first calls run eagerly (they learn the output shapes)
    with xdna_train.lazy_graph_capture() as nodes:
        step()
    return _C.plan_step_graph(nodes)


def shape(plan):
    """Placement without clone nodes and node numbers, and the submissions' stages."""
    # Autograd accumulates the clone path's gradient in place (add_): the same sum.
    placed = [(op.replace("add_.", "add."), w.split("#")[0] + w.split("#")[1].split(" ", 1)[-1] if "#" in w else w)
              for _, op, w in plan["placement"] if op != "aten::clone."]
    return placed, [[s.split("#")[0] for s in sub["stages"]] for sub in plan["submissions"]]


if __name__ == "__main__":
    cloned, plain = plan_of(lambda x: x.clone()), plan_of(lambda x: x)
    adds = [w for _, op, w in cloned["placement"] if op == "aten::add.Tensor"]
    check("the residual add of a clone is an NPU stage", adds and not any(w.startswith("host") for w in adds), str(adds))
    check("a clone residual places as the same block without the clone", shape(cloned) == shape(plain),
          str([(a, b) for a, b in zip(shape(cloned)[0], shape(plain)[0]) if a != b][:6]))
    clones = [w for _, op, w in cloned["placement"] if op == "aten::clone."]
    check("the clone itself stays a host node (a lazy alias)", len(clones) == 1 and clones[0].startswith("host"), str(clones))
    # A channels-last clone is a real layout change: it does not alias.
    last = plan_of(lambda x: x.clone(memory_format=torch.channels_last))
    adds = [w for _, op, w in last["placement"] if op == "aten::add.Tensor"]
    check("a channels-last clone does not alias its input", adds and all(w.startswith("host") for w in adds), str(adds))
    print("ALL OK" if not failures else f"FAILED: {failures}")
