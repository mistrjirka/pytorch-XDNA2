#!/usr/bin/env python3
"""Hardware: a conv's dX joins the previous act backward's epilogue when its
gradient is an act backward's rows (no BatchNorm: VGG, lab04's perceptual
loss) or a finished tensor (a loss gradient straight into the last conv). Every planned stage must run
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
    def __init__(self, relu_head, k=3):
        super().__init__()
        self.c0 = nn.Conv2d(64, 128, 3, padding=1)
        self.c1 = nn.Conv2d(128, 128, k, padding=k // 2)
        self.c2 = nn.Conv2d(128, 128, k, padding=k // 2)
        self.relu_head = relu_head

    def forward(self, x):
        y = self.c2(F.relu(self.c1(F.relu(self.c0(x)))))
        return F.relu(y) if self.relu_head else y


def step(net, opt, x, target):
    # An MSE to a fixed target keeps the ReLUs alive (a mean of the output
    # would drive it below zero within two steps).
    opt.zero_grad(set_to_none=True)
    loss = F.mse_loss(net(x).float(), target)
    loss.backward()
    opt.step()
    return loss.item()


# Positive inputs: the weight gradients' pixel sums then do not cancel, so
# bf16 rounding stays small against CPU fp32 (random-sign inputs and a mean
# near 0 left the host path itself 26 % off on c0).
x = torch.rand(2, 64, 16, 16, generator=torch.Generator().manual_seed(1)).bfloat16()
target = torch.rand(2, 128, 16, 16, generator=torch.Generator().manual_seed(2))
# relu head: c2's gradient is act 2's epilogue rows (dz an epi stage); per
# step 3 conv + 3 act forward, 3 epilogues backward (two with a fused dX).
# loss head: c2's gradient is the host loss's (a finished tensor: dense dX
# of an outside dY); 3 conv + 2 act forward, 2 epilogues backward, both with
# a fused dX. c0's dX is not needed (x needs no grad).
# 1x1 loss head: c1 and c2 1x1 (lab04's head conv12): both dX run as a 3x3
# with only the centre tap, in the same stages as the loss head.
for relu_head, k, stages in ((True, 3, 6 + 3), (False, 3, 5 + 2), (False, 1, 5 + 2)):
    name = ("relu head" if relu_head else "loss head") + (" 1x1" if k == 1 else "")
    torch.manual_seed(0)
    net = Net(relu_head, k).to("xdna", torch.bfloat16)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    step(net, opt, x.to("xdna"), target.to("xdna"))  # the eager first step learns the shapes
    reference = Net(relu_head, k)
    reference.load_state_dict({k: v.cpu().float() for k, v in net.state_dict().items()})
    reference_opt = torch.optim.Adam(reference.parameters(), lr=1e-4)
    state = copy.deepcopy(opt.state_dict())
    reference_opt.load_state_dict({"param_groups": state["param_groups"], "state": {
        i: {key: value.cpu().float() for key, value in entry.items()} for i, entry in state["state"].items()}})
    keys = ("lazy_graph_chains", "lazy_graph_backward_chains", "lazy_graph_chain_stages")
    before = xdna_train.allocator_stats()
    losses = [step(net, opt, x.to("xdna"), target.to("xdna")) for _ in range(2)]
    after = xdna_train.allocator_stats()
    chains = [after[k] - before[k] for k in keys]
    check(f"{name}: every planned stage runs on the NPU", chains == [4, 2, 2 * stages], str(chains))
    expected = [step(reference, reference_opt, x.float(), target) for _ in range(2)]
    check(f"{name}: graph-step losses within 1 % of CPU fp32",
          all(abs(a - b) <= 0.01 * abs(b) for a, b in zip(losses, expected)), f"{losses} vs {expected}")
    grads = {n: p.grad.cpu().float() for n, p in net.named_parameters()}
    # Measured against CPU fp32 with c2's dX on the host / in the chain:
    # relu head 2.0-3.5 % / 1.9-5.3 %, loss head 0.4-4.6 % / 0.4-7.4 %. Only
    # c0 (deepest) moves: each NPU dX pass rounds once (the known chain
    # drift); c1 and c2 stay equal. A dX from wrong rows is far beyond 8 %.
    for n, p in reference.named_parameters():
        rel = float((grads[n] - p.grad).norm() / p.grad.norm().clamp_min(1e-12))
        check(f"{name}: {n} gradient within 8 % of CPU fp32", rel <= 0.08, f"relative error {rel:.4f}")
    # The plan places c1's and c2's dX (c0 has none) in a submission.
    # Captured in NPU mode 0: running chains would reorder the recorded nodes.
    xdna_train.set_npu_mode(0)
    with xdna_train.lazy_graph_capture() as nodes:
        step(net, opt, x.to("xdna"), target.to("xdna"))
    xdna_train.set_npu_mode(2)
    placed = [w for _, op, w in xdna_train.device._C.plan_step_graph(nodes)["placement"]
              if op.startswith("aten::convolution_backward")]
    check(f"{name}: both dX in a submission", sum(w.startswith("dX in") for w in placed) == 2, str(placed))
print("ALL OK" if not failures else f"FAILED: {failures}")
