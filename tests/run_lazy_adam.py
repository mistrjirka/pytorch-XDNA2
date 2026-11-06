#!/usr/bin/env python3
"""Plan step 5, the optimizer engine: Adam / AdamW of eligible 3x3 conv
weights (cin, cout multiples of 128) runs on the NPU (adam.py), the other
parameters (here the BatchNorms') in one flat arena per optimizer call (Adam
stage only, adam_layout::flat_layout).  Per step, from the step's own inputs
(parameter, gradient, moments, step count copied to the CPU first), every
parameter and moment after opt.step() equals torch's CPU fused Adam within
1 bf16 ulp (the engine's sqrt / division are Newton steps), or within
2^-16 of the tensor's RMS: where m + (1 - b1) (g - m) or p - update cancels
to a remainder near zero, both are fp32 rounding at the inputs' scale
(seen: -1e-13 vs 0 for inputs ~5e-5); and the eligible weights were
stepped on the NPU, with the gradient the dW program wrote into their state.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_adam.py
"""
import os
import sys

os.environ.setdefault("XDNA_LAZY_GRAPH", "1")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train import device

xdna_train.register_xdna_device()
STEPS = 4
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def ulps(a, b):
    """|a - b| in bf16 spacings at the larger magnitude (a value near zero may
    differ in sign: its bit patterns are far apart, the values are not)."""
    a, b = a.double(), b.double()
    m = torch.maximum(a.abs(), b.abs()).clamp_min(1e-38)
    return (a - b).abs() / torch.exp2(torch.floor(torch.log2(m)) - 7)


class Net(nn.Module):
    """Every conv eligible; the BNs take the CPU fallback.  Forward one chain
    (the skip leaves from relu(add), as in resnet blocks: a BatchNorm output
    with two readers would keep the chain off, a planner TODO).  The
    backward chain reads c1's dX with the skip gradient (dX B taps only: D 9
    objects per chunk) and c2's with dY = BN2's dz (a prologue slot per
    chunk: D 10)."""
    def __init__(self):
        super().__init__()
        self.c0 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.c1 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(256, 128, 3, padding=1, bias=False)
        self.c3 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.bn0, self.bn1, self.bn2 = nn.BatchNorm2d(128), nn.BatchNorm2d(256), nn.BatchNorm2d(128)

    def forward(self, x):
        a = F.relu(self.bn0(self.c0(x)) + x)
        h = F.relu(self.bn1(self.c1(a)))
        return self.c3(F.relu(self.bn2(self.c2(h)) + a))


# clip: the gradients scaled in place on the host before the step (G in the
# state is then stale: the engine must repack it from the tensors).
for opt_name, cls, wd, clip in (("Adam", torch.optim.Adam, 0.0, False), ("AdamW", torch.optim.AdamW, 0.01, False),
                                ("Adam + clip", torch.optim.Adam, 0.0, True),
                                ("Adam fresh layout", torch.optim.Adam, 0.0, False)):
    fresh_layout = opt_name == "Adam fresh layout"
    torch.manual_seed(0)
    net = Net().bfloat16().to("xdna")
    x = torch.randn(8, 128, 8, 8).bfloat16().to("xdna")
    opt = cls(net.parameters(), lr=1e-3, weight_decay=wd)
    params = dict(net.named_parameters())
    n0 = xdna_train.allocator_stats()["npu_adam_params"]
    g0 = xdna_train.allocator_stats()["npu_adam_g_state"]
    f0 = xdna_train.allocator_stats()["npu_adam_f_reads"]
    d0 = xdna_train.allocator_stats()["npu_adam_d_reads"]
    flat0 = xdna_train.allocator_stats()["npu_adam_flat_params"]
    worst = {}
    # Host reads only after loss.item() (one flush per step, as training
    # runs: a read inside the step splits the graph and changes what the
    # chains cover).  The snapshot then holds the next step's inputs.
    snap = None
    first_state_requests = xdna_train.allocator_stats()["lazy_graph_optimizer_state_requests"]
    first_executions = xdna_train.allocator_stats()["lazy_graph_optimizer_executions"]
    first_packing_requests = xdna_train.allocator_stats()["lazy_graph_optimizer_packing_requests"]
    first_boundary_requests = xdna_train.allocator_stats()["lazy_graph_optimizer_boundary_packing_requests"]
    first_two_d_reads = 0
    if clip or fresh_layout:
        # Prior cases warm the schema, not this new parameter's state. Seed a
        # reference so the declared first allocation/update is checked too.
        check(f"{opt_name}: fresh optimizer starts without state", not opt.state)
        initial = {n: p.detach().cpu().clone() for n, p in params.items()}
        snap = {"opt": {n: [p, torch.zeros_like(p), torch.zeros_like(p), torch.zeros((), dtype=torch.float32)]
                        for n, p in initial.items()}}
        if fresh_layout:
            snap["state"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = net(x).float().square().mean()
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1e-4)
        if (clip or fresh_layout) and step == 0:
            device._C.record_program_streams(True)
        opt.step()
        loss.item()
        if step == 1:
            first_two_d_reads = xdna_train.allocator_stats()["npu_adam_d_reads"] - d0
            if fresh_layout:
                check(f"{opt_name}: second backward reads the initial D packs", first_two_d_reads == 3,
                      f"{first_two_d_reads} B buffers")
        if (clip or fresh_layout) and step == 0:
            streams = device._C.record_program_streams(False)
            packings = xdna_train.allocator_stats()["lazy_graph_optimizer_packing_requests"] - first_packing_requests
            check(f"{opt_name}: first update consumes all consumer packing demands", packings == 4, f"{packings} requests")
            check(f"{opt_name}: first update writes requested D slot 9", any(
                stream["family"] == "adam" and "_s9" in stream["key"]
                for submission in streams for stream in submission["streams"]))
        if clip and step == 0:
            boundaries = xdna_train.allocator_stats()["lazy_graph_optimizer_boundary_packing_requests"] - first_boundary_requests
            check(f"{opt_name}: first update consumes demands across the clipping flush", boundaries == 4,
                  f"{boundaries} boundary requests")
        if (clip or fresh_layout) and step == 0:
            requests = xdna_train.allocator_stats()["lazy_graph_optimizer_state_requests"] - first_state_requests
            check(f"{opt_name}: fresh state consumes planned initialization", requests == 4, f"{requests} requests")
            executions = xdna_train.allocator_stats()["lazy_graph_optimizer_executions"] - first_executions
            check(f"{opt_name}: first step uses the planned node executor", executions == 1, f"{executions} executions")
        if snap is not None:
            if not clip:
                # The gradient (the engine's input, read from G): conv weights
                # vs FP32 on the CPU from the step's weights.  Convs before BN +
                # ReLU: bf16 mask flips give 8-13 % with the graph off too
                # (deeper: more); a wrong G gave ~100 %.
                ref = Net().float()
                ref.load_state_dict({k: v.float() for k, v in snap["state"].items()})
                ref(x.cpu().float()).square().mean().backward()
                for n, tol in (("c0.weight", 0.3), ("c1.weight", 0.3), ("c2.weight", 0.3), ("c3.weight", 0.05)):
                    g, r = params[n].grad.detach().cpu().float(), dict(ref.named_parameters())[n].grad
                    rel = ((g - r).norm() / r.norm()).item()
                    check(f"{opt_name}: {n} grad step {step} vs fp32", rel < tol, f"rel {rel:.4f}")
            for n, p in params.items():
                pc, mc, vc, sc = (t.clone() for t in snap["opt"][n])
                gc = p.grad.detach().cpu().clone()
                sc = sc + 1  # the optimizer increments the step before the fused kernel
                fn = torch._fused_adamw_ if cls is torch.optim.AdamW else torch._fused_adam_
                fn([pc], [gc], [mc], [vc], [], [sc], lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=wd, eps=1e-8,
                   amsgrad=False, maximize=False)
                s = opt.state[p]
                for tag, got, ref_t in (("param", p, pc), ("exp_avg", s["exp_avg"], mc), ("exp_avg_sq", s["exp_avg_sq"], vc)):
                    g_, r_ = got.detach().cpu().double(), ref_t.double()
                    atol = 2.0 ** -16 * r_.square().mean().sqrt().item()
                    uu = ulps(g_, r_)
                    bad = ((uu > 1) & ((g_ - r_).abs() > atol)).sum().item()
                    u = uu[(g_ - r_).abs() > atol].max().item() if bad else min(1.0, uu.max().item())
                    w = worst.get((n, tag), (0, 0))
                    worst[(n, tag)] = (max(w[0], u), w[1] + bad)
        snap = {"state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                "opt": {n: [t.detach().cpu().clone() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"],
                                                                 opt.state[p]["step"])] for n, p in params.items()}}
    if not clip:
        # Steady training (no host reads but the loss): parameters and
        # moments stay on the NPU, their tensors unfilled; a read fills one.
        # Except c3's weight: its dX (dY = the loss gradient, from outside
        # the chains) runs per op and packs the weight from the host: one
        # fill per step (TODO in the backend). And the 6 BatchNorm parameters:
        # the flat arena steps them on the NPU, the CPU BatchNorm reads them
        # (one fill each per step, until BatchNorm runs on the NPU here).
        # (A warm-up step first: the snapshot reads above left the tensors filled.)
        for i in range(4):
            if i == 1:
                h0 = xdna_train.allocator_stats()["npu_adam_host_fills"]
            opt.zero_grad(set_to_none=True)
            loss = net(x).float().square().mean()
            loss.backward()
            opt.step()
            loss.item()
        h1 = xdna_train.allocator_stats()["npu_adam_host_fills"]
        w1 = params["c1.weight"].detach().cpu()
        h2 = xdna_train.allocator_stats()["npu_adam_host_fills"]
        check(f"{opt_name}: steady steps leave the tensors on the NPU", h1 - h0 == 3 * (1 + 6) and h2 == h1 + 1 and
              bool(torch.isfinite(w1.float()).all()), f"fills {h1 - h0} in 3 steps (c3, 6 BN parameters), {h2 - h1} for one read")
    stepped = xdna_train.allocator_stats()["npu_adam_params"] - n0
    g_state = xdna_train.allocator_stats()["npu_adam_g_state"] - g0
    f_reads = xdna_train.allocator_stats()["npu_adam_f_reads"] - f0
    d_reads = xdna_train.allocator_stats()["npu_adam_d_reads"] - d0
    flat = xdna_train.allocator_stats()["npu_adam_flat_params"] - flat0
    n_steps = STEPS + (0 if clip else 4)
    # The BatchNorm weights and biases (6) step in one flat arena per call.
    check(f"{opt_name}: BatchNorm parameters step in the flat arena", flat == 6 * n_steps,
          f"{flat} parameter steps (6 x {n_steps})")
    check(f"{opt_name}: eligible weights on the NPU", stepped == 4 * n_steps, f"{stepped} parameter steps (4 x {n_steps})")
    # The dW program wrote G into the state; the host read of the gradient
    # filled the tensor from there.  From step 2: the state exists once the
    # optimizer has stepped the weight.
    want = 0 if clip else 4 * (n_steps - 1)
    check(f"{opt_name}: the dW's G used as it lay" + (" (none: clipped)" if clip else ""), g_state == want,
          f"{g_state} of {stepped}")
    # The chains' B buffers are the engine's packed weights: forward (F, 5
    # output blocks) from step 2, dX (D, 3 input blocks) once the requested
    # layout is packed. Fresh planned state must already supply step 2 above.
    # Cold schema learning can split earlier graphs, so check all later steps
    # separately. Clipping also splits the graph (fewer chains).
    want_f, want_d = 5 * (n_steps - 1), first_two_d_reads + 3 * (n_steps - 2)
    check(f"{opt_name}: forward weights read from F", f_reads > 0 if clip else f_reads == want_f, f"{f_reads} B buffers")
    check(f"{opt_name}: dX weights read from D", d_reads > 0 if clip else d_reads == want_d, f"{d_reads} B buffers")
    for (n, tag), (u, bad) in sorted(worst.items()):
        check(f"{opt_name}: {n} {tag} vs torch fused", bad == 0, f"max {u:.0f} ulp, {bad} values off, steps {1 if clip or fresh_layout else 2}-{STEPS}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
