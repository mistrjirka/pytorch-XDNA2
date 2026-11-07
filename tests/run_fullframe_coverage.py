"""The full-frame conv shapes the deleted per-op engines ran (plan step 6) run on
catalogue chains: forward, dX and dW of each, on the NPU, within the NPU
tolerance against CPU fp32 (tests/npu_tolerance.py).

The B4 584x564 shapes hold tensors over 256 MiB: a stream reaches past its
first address region (one-buffer patches), a cat part that large is read as
one tensor, and a wide one-source conv chains its chunks in parts.

Large (about 4 GB of host memory, a few minutes the first time: streams
compile on demand). Usage: run_fullframe_coverage.py [CASE ...]
"""
import sys
from pathlib import Path

import torch
import xdna_train
from xdna_train import device

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_tolerance import within

xdna_train.register_xdna_device()
C = device._C
B = 4
# (name, input channels per cat part, output channels, height, width)
CASES = {
    "res146": ((128,), 128, 146, 141),
    "dec292": ((256,), 128, 292, 282),
    "dec584": ((256,), 128, 584, 564),
    "conv11": ((195,), 64, 584, 564),
    "cat584": ((128, 64), 64, 584, 564),
}


def run(parts, cout, h, w, dev, dtype, data):
    xs, weight, grad = data
    inputs = [x.detach().to(dev, dtype).clone().requires_grad_() for x in xs]
    wgt = weight.detach().to(dev, dtype).clone().requires_grad_()
    x = torch.cat(inputs, 1) if len(inputs) > 1 else inputs[0]
    y = torch.nn.functional.conv2d(x, wgt, padding=1)
    y.backward(grad.to(dev, dtype))
    return y.detach().cpu().float(), inputs[0].grad.cpu().float(), wgt.grad.cpu().float()


failures = []
for name in sys.argv[1:] or CASES:
    parts, cout, h, w = CASES[name]
    torch.manual_seed(0)
    cin = sum(parts)
    data = ([torch.randn(B, c, h, w) for c in parts],
            torch.randn(cout, cin, 3, 3) * (2.0 / (9 * cin)) ** 0.5, torch.randn(B, cout, h, w))
    fp32 = run(parts, cout, h, w, "cpu", torch.float32, data)
    bf16 = run(parts, cout, h, w, "cpu", torch.bfloat16, data)
    for step in range(2):  # the first step learns shapes and compiles; the second replays
        before = dict(C.allocator_stats())
        got = run(parts, cout, h, w, "xdna", torch.bfloat16, data)
        after = C.allocator_stats()
        chains = after["lazy_graph_chains"] - before["lazy_graph_chains"]
        backward = after["lazy_graph_backward_chains"] - before["lazy_graph_backward_chains"]
        checks = {label: within(a, b, c) for label, a, b, c in zip(("y", "dx", "dw"), got, bf16, fp32)}
        # One forward chain and one backward chain (dX with its dW) per step.
        ok = chains >= 2 and backward >= 1 and all(r[0] for r in checks.values())
        print(f"{name} step {step}: chains {chains} backward {backward} " +
              " ".join(f"{k} {r[1]:.4f}/{r[2]:.4f}" for k, r in checks.items()) + (" OK" if ok else " FAIL"),
              flush=True)
        if not ok:
            failures.append(f"{name} step {step}")
    del data, fp32, bf16, got
print("FULLFRAME COVERAGE OK" if not failures else f"FULLFRAME COVERAGE FAILED {failures}")
raise SystemExit(1 if failures else 0)
