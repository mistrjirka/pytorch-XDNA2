#!/usr/bin/env python3
"""An optimizer consumes its cross-flush gradients, not another model's jobs."""
import os

# Keep both deferred jobs pending so the claim contract is observable.
os.environ["XDNA_ASYNC_DW"] = "0"
os.environ.setdefault("XDNA_LAZY_GRAPH", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")

import torch
import xdna_train
from xdna_train.device import _C


def dw_count(records):
    return sum(stream["key"].startswith("dw:") for sub in records for stream in sub["streams"])


def model():
    return torch.nn.Conv2d(128, 128, 3, padding=1, bias=False).to("xdna", torch.bfloat16)


def backward(net, x):
    loss = net(x).float().square().mean()
    loss.backward()
    return loss


def check_update(net, optimizer, initial):
    gradient = net.weight.grad.detach().cpu().clone()
    p, m, v = initial.clone(), torch.zeros_like(initial), torch.zeros_like(initial)
    torch._fused_adam_([p], [gradient], [m], [v], [], [torch.ones((), dtype=torch.float32)],
                       lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0., eps=1e-8,
                       amsgrad=False, maximize=False)
    state = optimizer.state[net.weight]
    for name, got, expected in (("P", net.weight, p), ("M", state["exp_avg"], m), ("V", state["exp_avg_sq"], v)):
        got, expected = got.detach().cpu().double(), expected.double()
        error = (got - expected).abs()
        scale = torch.maximum(got.abs(), expected.abs()).clamp_min(1e-38)
        ulp = torch.exp2(torch.floor(torch.log2(scale)) - 7)
        atol = 2.0 ** -16 * expected.square().mean().sqrt()
        assert not bool(((error > ulp) & (error > atol)).any()), name


torch.manual_seed(19)
x = torch.randn(8, 128, 8, 8).to("xdna", torch.bfloat16)
warm = model()
warm_optimizer = torch.optim.Adam(warm.parameters(), lr=1e-3)
for _ in range(2):
    warm_optimizer.zero_grad(set_to_none=True)
    loss = backward(warm, x)
    warm_optimizer.step()
    loss.item()

# Keep warm parameters alive while creating distinct fresh parameter storages.
a, b = model(), model()
opt_a, opt_b = torch.optim.Adam(a.parameters(), lr=1e-3), torch.optim.Adam(b.parameters(), lr=1e-3)
initial_a, initial_b = a.weight.detach().cpu().clone(), b.weight.detach().cpu().clone()
_C.record_program_streams(True)
loss_a, loss_b = backward(a, x), backward(b, x)
xdna_train.synchronize()
assert dw_count(_C.record_program_streams(False)) == 0, "setup ran deferred gradients"

counts = []
for name, net, optimizer, initial in (("A", a, opt_a, initial_a), ("B", b, opt_b, initial_b)):
    before = _C.allocator_stats()["lazy_graph_optimizer_state_requests"]
    _C.record_program_streams(True)
    optimizer.step()
    xdna_train.synchronize()
    count = dw_count(_C.record_program_streams(False))
    assert _C.allocator_stats()["lazy_graph_optimizer_state_requests"] - before == 1, "optimizer was not planned"
    assert count == 1, (name, "unrelated or missing dW", count)
    counts.append(count)
    check_update(net, optimizer, initial)
    print(name, "one required dW, first P/M/V match CPU fused Adam", flush=True)
assert counts == [1, 1]
print("DEFERRED BATCH SCOPE OK", flush=True)
