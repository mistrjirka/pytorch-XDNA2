#!/usr/bin/env python3
"""Saved optimizer values see the old state in planned and per-op execution."""
import os
from pathlib import Path
import subprocess
import sys


def child(graph):
    os.environ["XDNA_LAZY_GRAPH"] = str(graph)
    os.environ.setdefault("XDNA_NPU_MODE", "2")
    os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
    import torch
    import torch.nn.functional as F
    import xdna_train

    shape = (128, 128, 3, 3)
    p = torch.full(shape, 0.5, dtype=torch.bfloat16, device="xdna")
    g = torch.full(shape, 0.25, dtype=torch.bfloat16, device="xdna")
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    reference = [torch.full(shape, 0.5, dtype=torch.bfloat16),
                 torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(shape, dtype=torch.bfloat16)]
    reference_g = torch.full(shape, 0.25, dtype=torch.bfloat16)
    before = xdna_train.allocator_stats()
    for step in (1, 2):
        torch._fused_adam_([p], [g], [m], [v], [], [torch.tensor(float(step))],
                           lr=0.1, beta1=0.9, beta2=0.999, weight_decay=0., eps=1e-8,
                           amsgrad=False, maximize=False)
        xdna_train.synchronize()
        torch._fused_adam_([reference[0]], [reference_g], [reference[1]], [reference[2]], [],
                           [torch.tensor(float(step))], lr=0.1, beta1=0.9, beta2=0.999,
                           weight_decay=0., eps=1e-8, amsgrad=False, maximize=False)
        if step == 1:
            # No host read of the source state. These results are not aliases.
            ready = xdna_train.allocator_stats()
            saved = [F.relu(value) for value in (p, m, v)]
            expected = [value.clone() for value in reference]
            xdna_train.synchronize()
            created = xdna_train.allocator_stats()
            assert created["lazy_created"] - ready["lazy_created"] >= 3, "saved values were not lazy"
            assert created["lazy_materialized"] == ready["lazy_materialized"], "saved values materialized early"
            fills = created["npu_adam_host_fills"]
    updated = xdna_train.allocator_stats()
    assert updated["npu_adam_params"] - before["npu_adam_params"] == 2, "optimizer was not on the NPU"
    # The graph records both steps (a catalogue op declares its output
    # metadata: no eager first run to learn it).
    assert updated["lazy_graph_optimizer_executions"] - before["lazy_graph_optimizer_executions"] == 2 * graph, "wrong optimizer entry"
    assert updated["single_op_optimizer_executions"] - before["single_op_optimizer_executions"] == 2 * (1 - graph), "single-op optimizer bypassed its plan"
    if not graph:
        assert updated["step_plan_cache_hits"] > before["step_plan_cache_hits"], "single-op optimizer rebuilt its metadata plan"
    assert updated["npu_adam_host_fills"] - fills == 3, "old state was not preserved before overwrite"
    for name, old, wanted, current, now in zip(("P", "M", "V"), saved, expected, (p, m, v), reference):
        got = old.cpu()
        assert torch.equal(got, wanted), (name, "saved", got.flatten()[0], wanted.flatten()[0])
        got = current.cpu()
        assert torch.equal(got, now), (name, "current", got.flatten()[0], now.flatten()[0])
    print(f"graph{graph}: saved and current P/M/V exact, two NPU steps", flush=True)

    # Two optimizers share P, but their moment storages are independent.
    shared = torch.full(shape, 0.5, dtype=torch.bfloat16, device="xdna")
    shared_ref = torch.full(shape, 0.5, dtype=torch.bfloat16)
    moments = [(torch.zeros_like(shared), torch.zeros_like(shared)) for _ in range(2)]
    moment_refs = [(torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(shape, dtype=torch.bfloat16)) for _ in range(2)]
    before = xdna_train.allocator_stats()
    for iteration, (index, value, step) in enumerate(((0, 0.25, 1), (1, -0.125, 1), (0, 0.25, 2))):
        gradient = torch.full(shape, value, dtype=torch.bfloat16, device="xdna")
        gradient_ref = torch.full(shape, value, dtype=torch.bfloat16)
        m, v = moments[index]
        mr, vr = moment_refs[index]
        fills_before = xdna_train.allocator_stats()["npu_adam_host_fills"]
        torch._fused_adam_([shared], [gradient], [m], [v], [], [torch.tensor(float(step))],
                           lr=0.125, beta1=0.9, beta2=0.999, weight_decay=0., eps=1e-8,
                           amsgrad=False, maximize=False)
        xdna_train.synchronize()
        torch._fused_adam_([shared_ref], [gradient_ref], [mr], [vr], [], [torch.tensor(float(step))],
                           lr=0.125, beta1=0.9, beta2=0.999, weight_decay=0., eps=1e-8,
                           amsgrad=False, maximize=False)
        if iteration == 0:
            saved_moments = [F.relu(tensor) for tensor in moments[0]]
            old_moments = [tensor.clone() for tensor in moment_refs[0]]
            xdna_train.synchronize()
        if iteration == 1:
            # Only P transfers to B. A's moments must stay device-resident.
            assert xdna_train.allocator_stats()["npu_adam_host_fills"] - fills_before == 1, "switch spilled independent moments"
    after = xdna_train.allocator_stats()
    assert after["npu_adam_params"] - before["npu_adam_params"] == 3, "shared-parameter updates were not on NPU"
    assert after["lazy_graph_optimizer_executions"] - before["lazy_graph_optimizer_executions"] == 3 * graph
    assert after["single_op_optimizer_executions"] - before["single_op_optimizer_executions"] == 3 * (1 - graph)
    for index in range(2):
        for name, tensor, expected in zip(("M", "V"), moments[index], moment_refs[index]):
            got = tensor.cpu()
            assert torch.equal(got, expected), (index, name, got.flatten()[0], expected.flatten()[0])
    assert torch.equal(shared.cpu(), shared_ref), "shared parameter update differs"
    for saved, expected in zip(saved_moments, old_moments):
        assert torch.equal(saved.cpu(), expected), "saved first-optimizer moments changed"
    print(f"graph{graph}: shared P and independent A/B/A moments exact, no moment spill", flush=True)

    # A later explicit-gradient update can replace G without another backward.
    # Two identical backwards give an exact NPU reference, not an FP32 oracle.
    torch.manual_seed(23)
    net = torch.nn.Conv2d(128, 128, 3, padding=1, bias=False).to("xdna", torch.bfloat16)
    x = torch.randn(8, 128, 8, 8).to("xdna", torch.bfloat16)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

    def backward():
        loss = net(x).float().square().mean()
        loss.backward()
        xdna_train.synchronize()
        return loss

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = backward()
        optimizer.step()
        loss.item()
    optimizer.zero_grad(set_to_none=True)
    loss = backward()
    reference_gradient = net.weight.grad.detach().cpu().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = backward()
    saved_gradient = net.weight.grad.detach()
    before = xdna_train.allocator_stats()
    optimizer.step()
    xdna_train.synchronize()
    after = xdna_train.allocator_stats()
    assert after["npu_adam_g_state"] - before["npu_adam_g_state"] == 1, "fixture did not consume state G"
    state = optimizer.state[net.weight]
    other = torch.full_like(net.weight, -0.125)
    step = state["step"].detach().cpu().clone() + 1
    before = xdna_train.allocator_stats()
    torch._fused_adam_([net.weight], [other], [state["exp_avg"]], [state["exp_avg_sq"]], [], [step],
                       lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0., eps=1e-8,
                       amsgrad=False, maximize=False)
    xdna_train.synchronize()
    after = xdna_train.allocator_stats()
    assert after["npu_adam_params"] - before["npu_adam_params"] == 1, "explicit-gradient update was not on NPU"
    assert after["npu_adam_g_state"] == before["npu_adam_g_state"], "new gradient was not repacked"
    assert torch.equal(saved_gradient.cpu(), reference_gradient), "saved gradient changed after explicit-gradient repack"
    print(f"graph{graph}: saved gradient exact after a later explicit-gradient repack", flush=True)


if len(sys.argv) == 3 and sys.argv[1] == "--child":
    child(int(sys.argv[2]))
else:
    # The controller owns no NPU context while its serial children run.
    for graph in (0, 1):
        run = subprocess.run([sys.executable, __file__, "--child", str(graph)],
                             cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=90)
        print(run.stdout, end="", flush=True)
        if run.returncode:
            print(run.stderr, file=sys.stderr, end="", flush=True)
            raise SystemExit(run.returncode)
    print("SAVED OPTIMIZER VALUES OK", flush=True)
