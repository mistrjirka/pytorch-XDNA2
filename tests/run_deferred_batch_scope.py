#!/usr/bin/env python3
"""An optimizer consumes its cross-flush gradients, not another model's jobs."""
import gc
import os
import weakref

# Keep both deferred jobs pending so the claim contract is observable.
os.environ["XDNA_ASYNC_DW"] = "0"
os.environ.setdefault("XDNA_LAZY_GRAPH", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

graph = int(os.environ["XDNA_LAZY_GRAPH"])

import torch
import xdna_train
from xdna_train.device import _C


def dw_count(records):
    return sum(stream["key"].startswith("dw:") for sub in records for stream in sub["streams"])


def dw_runs():
    return xdna_train.mapped_cpu_stats().get("npu_conv3x3w.dw.run", {}).get("calls", 0)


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
    executions = _C.allocator_stats()["lazy_graph_optimizer_executions"]
    single = _C.allocator_stats()["single_op_optimizer_executions"]
    _C.record_program_streams(True)
    optimizer.step()
    xdna_train.synchronize()
    count = dw_count(_C.record_program_streams(False))
    assert _C.allocator_stats()["lazy_graph_optimizer_state_requests"] - before == 1, "optimizer was not planned"
    assert _C.allocator_stats()["lazy_graph_optimizer_executions"] - executions == graph, "wrong captured optimizer entry"
    assert _C.allocator_stats()["single_op_optimizer_executions"] - single == 1 - graph, "wrong single-op optimizer entry"
    assert count == 1, (name, "unrelated or missing dW", count)
    counts.append(count)
    check_update(net, optimizer, initial)
    print(name, "one required dW, first P/M/V match CPU fused Adam", flush=True)
assert counts == [1, 1]
# A saved gradient must survive collection of the parameter's map entry.
# Two identical backwards provide an exact reference without a CPU conv oracle.
opt_a.zero_grad(set_to_none=True)
reference_loss = backward(a, x)
xdna_train.synchronize()
reference_gradient = a.weight.grad.detach().cpu().clone()
opt_a.zero_grad(set_to_none=True)
runs_before = dw_runs()
saved_loss = backward(a, x)
xdna_train.synchronize()
assert dw_runs() == runs_before, "saved gradient ran early"
saved_gradient = a.weight.grad.detach()
parameter = weakref.ref(a.weight)
del a, opt_a, loss_a, reference_loss, saved_loss
gc.collect()
assert parameter() is None, "fixture retained the parameter"

# A new optimizer state collects dead map entries before the saved read.
c = model()
opt_c = torch.optim.Adam(c.parameters(), lr=1e-3)
loss_c = backward(c, x)
before = _C.allocator_stats()["lazy_graph_optimizer_state_requests"]
opt_c.step()
xdna_train.synchronize()
assert _C.allocator_stats()["lazy_graph_optimizer_state_requests"] - before == 1, "new state was not planned"
runs_before = dw_runs()
_C.record_program_streams(True)
got = saved_gradient.cpu()
records = _C.record_program_streams(False)
assert torch.equal(got, reference_gradient), "saved gradient changed after parameter collection"
assert dw_runs() - runs_before == 1, "saved state dW was not deferred"
assert dw_count(records) == 1, "state reader bypassed the common submission service"
stream = records[0]["streams"][0]
assert stream["key"].endswith("_g_R") and "--g-state 1 --snapshot 1" in stream["arguments"], stream
print("Saved gradient exact after parameter/state-entry collection", flush=True)
# A direct gradient read has no optimizer-supplied batch. It must not start an
# independent model's gradient. The existing async-off switch keeps both pending.
reader_a, reader_b = model(), model()
_C.record_program_streams(True)
reader_loss_a, reader_loss_b = backward(reader_a, x), backward(reader_b, x)
xdna_train.synchronize()
assert dw_count(_C.record_program_streams(False)) == 0, "reader setup ran deferred gradients"
for name, net in (("A", reader_a), ("B", reader_b)):
    _C.record_program_streams(True)
    gradient = net.weight.grad.detach().cpu()
    assert dw_count(_C.record_program_streams(False)) == 1, (name, "reader consumed unrelated or missing dW")
    assert bool(torch.isfinite(gradient).all()), name
    _C.record_program_streams(True)
    assert torch.equal(net.weight.grad.detach().cpu(), gradient), "repeated gradient read changed"
    assert dw_count(_C.record_program_streams(False)) == 0, "repeated reader reran dW"
    print(name, "direct reader consumes one required dW, repeated read is exact", flush=True)
# Engine admission must not bypass planned effects. Both gradients are outside
# this optimizer flush, and reading A must leave B pending even on CPU fallback.
a, b = model(), model()
opt_a, opt_b = torch.optim.Adam(a.parameters(), lr=1e-3), torch.optim.Adam(b.parameters(), lr=1e-3)
initial_a, initial_b = a.weight.detach().cpu().clone(), b.weight.detach().cpu().clone()
_C.record_program_streams(True)
loss_a, loss_b = backward(a, x), backward(b, x)
xdna_train.synchronize()
assert dw_count(_C.record_program_streams(False)) == 0, "fallback setup ran deferred gradients"
_C.set_npu_mode(1)
try:
    for name, net, optimizer, initial in (("A", a, opt_a, initial_a), ("B", b, opt_b, initial_b)):
        before = xdna_train.allocator_stats()
        _C.record_program_streams(True)
        optimizer.step()
        xdna_train.synchronize()
        count = dw_count(_C.record_program_streams(False))
        after = xdna_train.allocator_stats()
        assert after["lazy_graph_optimizer_executions"] - before["lazy_graph_optimizer_executions"] == graph, "wrong captured fallback entry"
        assert after["single_op_optimizer_executions"] - before["single_op_optimizer_executions"] == 1 - graph, "wrong single-op fallback entry"
        assert after["npu_adam_params"] == before["npu_adam_params"], "fallback ran an NPU optimizer"
        assert count == 1, (name, "fallback consumed unrelated or missing dW", count)
        check_update(net, optimizer, initial)
        print(name, "planned CPU optimizer consumes one required dW, P/M/V match CPU", flush=True)
finally:
    _C.set_npu_mode(2)
print("DEFERRED BATCH SCOPE OK", flush=True)
