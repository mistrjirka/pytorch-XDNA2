#!/usr/bin/env python3
"""1x1 conv on the conv3x3w core (tap class 1, the centre tap): forward and
dX on XDNA vs an FP32 CPU reference, with the NPU forced.  A wrong tap
offset or weight layout shifts or scrambles the output (errors near 100 %).
Also the RGB stem: a 3x3 conv with cin 3 runs as a 1x1 conv of its im2col
(a wrong tap order mixes the 9 shifts).

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv1x1.py
"""
import os
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch  # noqa: E402
import xdna_train  # noqa: E402
from xdna_train import device as xd  # noqa: E402

SHAPES = [  # B, Cin, H, W, Cout, bias
    (8, 64, 64, 64, 4, True),     # lab04 head (conv12)
    (16, 128, 16, 16, 128, False),
    (4, 27, 20, 20, 64, False),   # partial chunk
    (2, 64, 12, 67, 70, True),    # width strips
]
STEMS = [(8, 3, 64, 64, 64, True), (2, 3, 12, 67, 32, False)]  # 3x3, im2col
xdna_train.register_xdna_device()
failures = []


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


for k, (B, C, H, W, O, bias) in [(1, s) for s in SHAPES] + [(3, s) for s in STEMS]:
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(C, O, k, padding=k // 2, bias=bias).bfloat16()
    x = torch.randn(B, C, H, W).bfloat16()
    dy = torch.randn(B, O, H, W).bfloat16()
    ref = torch.nn.Conv2d(C, O, k, padding=k // 2, bias=bias)
    ref.load_state_dict({k: v.float() for k, v in conv.state_dict().items()})
    xr = x.float().requires_grad_()
    yr = ref(xr)
    yr.backward(dy.float())

    dev = conv.to("xdna")
    xx = x.to("xdna").requires_grad_()
    xd.reset_mapped_cpu_stats()
    y = dev(xx)
    y.backward(dy.to("xdna"))
    xdna_train.synchronize()  # the lazy graph records both convs; run them before counting
    st = xd.mapped_cpu_stats()
    # Per op, or (the forward and backward recorded as one graph) in chains.
    runs = {k: st.get(f"npu_conv3x3w.{k}.run", {}).get("calls", 0) + st.get(f"npu_chain.{c}", {}).get("calls", 0)
            for k, c in (("fwd", "fwd"), ("dx", "bwd"))}
    ey, ex = rel(y.cpu(), yr), rel(xx.grad.cpu(), xr.grad)
    ok = runs["fwd"] >= 1 and runs["dx"] >= 1 and ey < 0.02 and ex < 0.02
    print(f"k{k} B{B} {C}->{O} {H}x{W}: npu {runs} y rel {ey:.4f} dx rel {ex:.4f} {'OK' if ok else 'FAIL'}",
          flush=True)
    if not ok:
        failures.append((B, C, H, W, O))
# A stem whose input is a lazy LeakyReLU: the im2col taps carry its pointwise
# (the zero padding stays zero) and the pack reads it without writing it.
torch.manual_seed(0)
conv = torch.nn.Conv2d(3, 64, 3, padding=1).bfloat16()
x = torch.randn(4, 3, 20, 24).bfloat16()
ref = torch.nn.Conv2d(3, 64, 3, padding=1)
ref.load_state_dict({k: v.float() for k, v in conv.state_dict().items()})
yr = ref(torch.nn.functional.leaky_relu(x.float() - 0.3, 0.2))
dev = conv.to("xdna")
s0 = xdna_train.allocator_stats()
xd.reset_mapped_cpu_stats()
with torch.no_grad():
    y = dev(torch.nn.functional.leaky_relu(x.to("xdna") - 0.3, 0.2))
    xdna_train.synchronize()
s1 = xdna_train.allocator_stats()
fwd = sum(xd.mapped_cpu_stats().get(k, {}).get("calls", 0) for k in ("npu_conv3x3w.fwd.run", "npu_chain.fwd"))
ey = rel(y.cpu(), yr)
mat = s1["lazy_materialized"] - s0["lazy_materialized"]
ok = fwd >= 1 and ey < 0.02 and mat == 0
print(f"stem of a lazy value: npu fwd {fwd} y rel {ey:.4f} materialized {mat} {'OK' if ok else 'FAIL'}",
      flush=True)
if not ok:
    failures.append("stem of a lazy value")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
