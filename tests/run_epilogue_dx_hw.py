#!/usr/bin/env python3
"""Hardware: a conv's dX from an activation backward's rows. Without a
BatchNorm (VGG, lab04's perceptual loss) the gradient of conv k+1 is the
epilogue rows of act k+1's backward, and conv k+1's dX joins act k's
backward epilogue in the same backward chain. Every planned stage must run
on the NPU (2 graph steps), and the losses stay within 1 % of CPU fp32 from
the same state.

Run: PYTHONPATH=<repo> python tests/run_epilogue_dx_hw.py
"""
import copy
import os

os.environ["XDNA_LAZY_GRAPH"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c0 = nn.Conv2d(64, 128, 3, padding=1)
        self.c1 = nn.Conv2d(128, 128, 3, padding=1)
        self.c2 = nn.Conv2d(128, 128, 3, padding=1)

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(F.relu(self.c0(x))))))


def step(net, opt, x, target):
    # An MSE to a fixed target keeps the ReLUs alive (a mean of the output
    # would drive it below zero within two steps).
    opt.zero_grad(set_to_none=True)
    loss = F.mse_loss(net(x).float(), target)
    loss.backward()
    opt.step()
    return loss.item()


torch.manual_seed(0)
net = Net().to("xdna", torch.bfloat16)
opt = torch.optim.Adam(net.parameters(), lr=1e-4)
# Positive inputs: the weight gradients' pixel sums then do not cancel, so
# bf16 rounding stays small against CPU fp32 (random-sign inputs and a mean
# near 0 left the host path itself 26 % off on c0).
x = torch.rand(2, 64, 16, 16, generator=torch.Generator().manual_seed(1)).bfloat16()
target = torch.rand(2, 128, 16, 16, generator=torch.Generator().manual_seed(2))
step(net, opt, x.to("xdna"), target.to("xdna"))  # the eager first step learns the shapes
reference = Net()
reference.load_state_dict({k: v.cpu().float() for k, v in net.state_dict().items()})
reference_opt = torch.optim.Adam(reference.parameters(), lr=1e-4)
state = copy.deepcopy(opt.state_dict())
reference_opt.load_state_dict({"param_groups": state["param_groups"], "state": {
    i: {name: value.cpu().float() for name, value in entry.items()} for i, entry in state["state"].items()}})
keys = ("lazy_graph_chains", "lazy_graph_backward_chains", "lazy_graph_chain_stages")
before = xdna_train.allocator_stats()
losses = [step(net, opt, x.to("xdna"), target.to("xdna")) for _ in range(2)]
after = xdna_train.allocator_stats()
chains = [after[k] - before[k] for k in keys]
# Per step one forward chain (3 conv + 3 act) and one backward chain (3
# epilogues, two with a fused dX); c0's dX is not needed (x needs no grad).
check("every planned stage runs on the NPU", chains == [4, 2, 2 * (6 + 3)], str(chains))
expected = [step(reference, reference_opt, x.float(), target) for _ in range(2)]
check("graph-step losses within 1 % of CPU fp32", all(abs(a - b) <= 0.01 * abs(b) for a, b in zip(losses, expected)),
      f"{losses} vs {expected}")
grads = {n: p.grad.cpu().float() for n, p in net.named_parameters()}
# Measured against CPU fp32: the host backward 2.0-3.5 %, this chain 1.9-5.3 %
# (c0 deepest: each NPU dX pass rounds once; the known chain drift). A dX
# from the wrong rows or a missing epilogue is far beyond 6 %.
for n, p in reference.named_parameters():
    rel = float((grads[n] - p.grad).norm() / p.grad.norm().clamp_min(1e-12))
    check(f"{n} gradient within 6 % of CPU fp32", rel <= 0.06, f"relative error {rel:.4f}")
print("ALL OK" if not failures else f"FAILED: {failures}")
