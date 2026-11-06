#!/usr/bin/env python3
"""Hardware: lab04's ResNet block with `x_in = x.clone()` trains bit for bit
like the same block without the clone (lazy graph on). The planner links the
residual add through the clone, and autograd's in-place gradient sum (add_)
becomes the act backward's skip source, so both runs must execute the same
stages. Graph steps compared exactly from one state: losses, parameters, gradients.

Run: PYTHONPATH=<repo> python tests/run_clone_residual_hw.py
"""
import copy
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["XDNA_LAZY_GRAPH"] = "1"

import torch
import xdna_train

xdna_train.register_xdna_device()
from run_clone_planner import Block, check, failures  # noqa: E402


def make(keep):
    torch.manual_seed(0)
    net = Block(keep).to("xdna", torch.bfloat16)
    return net, torch.optim.Adam(net.parameters(), lr=1e-3)


def step(net, opt, x):
    opt.zero_grad(set_to_none=True)
    loss = net(x)
    loss.backward()
    opt.step()
    return loss.item()


# A graph's first step runs eagerly (it learns the output shapes), and the
# eager clone rounds the residual add on another path. So both nets take that
# step, then the cloned one gets the plain one's state, and the graph steps
# 2 and 3 must match bit for bit.
x = torch.randn(2, 64, 16, 16, generator=torch.Generator().manual_seed(1)).bfloat16().to("xdna")
plain, plain_opt = make(lambda t: t)
cloned, cloned_opt = make(lambda t: t.clone())
step(plain, plain_opt, x)
step(cloned, cloned_opt, x)
# The CPU fp32 reference of the graph steps, from the same state.
reference = Block(lambda t: t)
reference.load_state_dict({k: v.cpu().float() for k, v in plain.state_dict().items()})
reference_opt = torch.optim.Adam(reference.parameters(), lr=1e-3)
state = plain_opt.state_dict()
reference_opt.load_state_dict({"param_groups": state["param_groups"], "state": {
    i: {name: value.cpu().float() for name, value in entry.items()} for i, entry in state["state"].items()}})
cloned.load_state_dict(plain.state_dict())
# Optimizer.load_state_dict keeps state tensors already on the right device:
# without the copy both optimizers would share their moments.
cloned_opt.load_state_dict(copy.deepcopy(plain_opt.state_dict()))
def graph_steps(net, opt):
    """Two graph steps; their losses and how many chains ran on the NPU."""
    keys = ("lazy_graph_chains", "lazy_graph_backward_chains", "lazy_graph_chain_stages")
    before = xdna_train.allocator_stats()
    losses = [step(net, opt, x) for _ in range(2)]
    after = xdna_train.allocator_stats()
    return losses, [after[k] - before[k] for k in keys]


l1, chains1 = graph_steps(cloned, cloned_opt)
l0, chains0 = graph_steps(plain, plain_opt)
# Per step one forward chain (10 stages, the residual add among them) and one
# backward chain (6 stages): chains counts both, backward chains the second,
# stages their sum over two steps. A chain the executor refuses falls back
# per op, and then both runs could agree on the host.
check("both runs execute their forward and backward chains on the NPU", chains1 == chains0 == [4, 2, 2 * (10 + 6)],
      f"clone {chains1}, plain {chains0}")
s1, s0 = cloned.state_dict(), plain.state_dict()
g1 = {n: p.grad for n, p in cloned.named_parameters()}
g0 = {n: p.grad for n, p in plain.named_parameters()}
check("graph-step losses equal with and without the clone", l1 == l0, f"{l1} vs {l0}")
# The stem's BatchNorm feeds two prologues in one chain (conv1 and the
# residual add): each gets its own coefficient write. A missing one is far
# off; bf16 training stays within 1 % here.
lr = [step(reference, reference_opt, x.cpu().float()) for _ in range(2)]
check("graph-step losses within 1 % of CPU fp32", all(abs(a - b) <= 0.01 * abs(b) for a, b in zip(l0, lr)), f"{l0} vs {lr}")
check("parameters and buffers equal", all(torch.equal(s1[k].cpu(), s0[k].cpu()) for k in s0),
      str([k for k in s0 if not torch.equal(s1[k].cpu(), s0[k].cpu())]))
check("last gradients equal", all(torch.equal(g1[k].cpu(), g0[k].cpu()) for k in g0),
      str([k for k in g0 if not torch.equal(g1[k].cpu(), g0[k].cpu())]))
print("ALL OK" if not failures else f"FAILED: {failures}")
