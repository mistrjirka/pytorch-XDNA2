#!/usr/bin/env python3
"""Plan step 5, the optimizer engine: Adam / AdamW of eligible 3x3 conv
weights (cin, cout multiples of 128) runs on the NPU (adam.py), the other
parameters on the CPU fallback.  Per step, from the step's own inputs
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
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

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
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(128, 256, 3, padding=1, bias=False)  # eligible
        self.c2 = nn.Conv2d(256, 128, 3, padding=1, bias=False)  # eligible
        self.bn = nn.BatchNorm2d(256)                           # host fallback

    def forward(self, x):
        return self.c2(F.relu(self.bn(self.c1(x))))


# clip: the gradients scaled in place on the host before the step (G in the
# state is then stale: the engine must repack it from the tensors).
for opt_name, cls, wd, clip in (("Adam", torch.optim.Adam, 0.0, False), ("AdamW", torch.optim.AdamW, 0.01, False),
                                ("Adam + clip", torch.optim.Adam, 0.0, True)):
    torch.manual_seed(0)
    net = Net().bfloat16().to("xdna")
    x = torch.randn(8, 128, 8, 8).bfloat16().to("xdna")
    opt = cls(net.parameters(), lr=1e-3, weight_decay=wd)
    params = dict(net.named_parameters())
    n0 = xdna_train.allocator_stats()["npu_adam_params"]
    g0 = xdna_train.allocator_stats()["npu_adam_g_state"]
    worst = {}
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        net(x).float().square().mean().backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1e-4)
        if step <= 1 and not clip:
            # The gradient itself (the per-step check below reads it from the
            # same place the engine does): conv weights vs FP32 on the CPU.
            # c1 lies before BN + ReLU: bf16 mask flips give 8-13 % with the
            # graph off too; a wrong G gave ~100 %.
            ref = Net().float()
            ref.load_state_dict({k: v.detach().cpu().float() for k, v in net.state_dict().items()})
            ref(x.cpu().float()).square().mean().backward()
            for n, tol in (("c1.weight", 0.25), ("c2.weight", 0.05)):
                g, r = params[n].grad.detach().cpu().float(), dict(ref.named_parameters())[n].grad
                rel = ((g - r).norm() / r.norm()).item()
                check(f"{opt_name}: {n} grad step {step} vs fp32", rel < tol, f"rel {rel:.4f}")
        if step == 0:  # the state exists from the first step on
            opt.step()
            continue
        before = {}
        for n, p in params.items():
            s = opt.state[p]
            before[n] = [t.detach().cpu().clone() for t in (p, p.grad, s["exp_avg"], s["exp_avg_sq"], s["step"])]
        opt.step()
        for n, p in params.items():
            pc, gc, mc, vc, sc = before[n]
            sc = sc + 1  # the optimizer increments the step before the fused kernel
            fn = torch._fused_adamw_ if cls is torch.optim.AdamW else torch._fused_adam_
            fn([pc], [gc], [mc], [vc], [], [sc], lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=wd, eps=1e-8,
               amsgrad=False, maximize=False)
            s = opt.state[p]
            for tag, got, ref in (("param", p, pc), ("exp_avg", s["exp_avg"], mc), ("exp_avg_sq", s["exp_avg_sq"], vc)):
                g_, r_ = got.detach().cpu().double(), ref.double()
                atol = 2.0 ** -16 * r_.square().mean().sqrt().item()
                uu = ulps(g_, r_)
                bad = ((uu > 1) & ((g_ - r_).abs() > atol)).sum().item()
                u = uu[(g_ - r_).abs() > atol].max().item() if bad else min(1.0, uu.max().item())
                w = worst.get((n, tag), (0, 0))
                worst[(n, tag)] = (max(w[0], u), w[1] + bad)
    stepped = xdna_train.allocator_stats()["npu_adam_params"] - n0
    g_state = xdna_train.allocator_stats()["npu_adam_g_state"] - g0
    check(f"{opt_name}: eligible weights on the NPU", stepped == 2 * STEPS, f"{stepped} parameter steps (2 x {STEPS})")
    # The dW program wrote G into the state; the host read of the gradient
    # (the reference's copy) filled the tensor from there.  From step 2: the
    # state exists once the optimizer has stepped the weight.
    want = 0 if clip else 2 * (STEPS - 1)
    check(f"{opt_name}: the dW's G used as it lay" + (" (none: clipped)" if clip else ""), g_state == want,
          f"{g_state} of {stepped}")
    for (n, tag), (u, bad) in sorted(worst.items()):
        check(f"{opt_name}: {n} {tag} vs torch fused", bad == 0, f"max {u:.0f} ulp, {bad} values off, steps 2-{STEPS}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
