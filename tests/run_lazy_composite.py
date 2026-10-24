#!/usr/bin/env python3
"""Composite lazy values: a perceptual loss over NPU conv outputs kept in rows.

Features (conv outputs, a ReLU of one) are flattened and concatenated, the
target's subtracted, squared and averaged, as lab04's perceptual loss does.
The cat, sub, pow and the backward's elementwise ops stay lazy; mean runs the
chain in one pass over the rows.  Checks against ATen's CPU ops on the same
bf16 features: the concatenation and the gradient bit-equal, the loss within
2 bf16 ulps (the fused sum adds in another order), and the fused mean ran.
A gradient piece (the view a cat backward hands on) added to rows runs the
rows add on that piece computed into rows: bit-equal to the eager add.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_composite.py
"""
import os
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_CONV3X3W_MIN_MACS", "0")
os.environ.setdefault("XDNA_CONV3X3W_DW_MIN_MACS", "0")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import xdna_train  # noqa: E402

xdna_train.register_xdna_device()

# The conv shapes of run_dw_on_conv.py (their kernels are built already).
torch.manual_seed(0)
c1 = nn.Conv2d(64, 192, 3, padding=1, bias=False).bfloat16().to("xdna")
c2 = nn.Conv2d(192, 64, 3, padding=1, bias=False).bfloat16().to("xdna")
c3 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False).bfloat16().to("xdna")
for p in [*c1.parameters(), *c2.parameters(), *c3.parameters()]:
    p.requires_grad_(False)


def features(x, keep=None):
    B = x.shape[0]
    y1 = c1(x)
    y2 = torch.relu(c2(torch.relu(y1)))
    y3 = c3(y2)
    if keep is not None:
        keep.extend((y1, y2, y3))
    return [y.clone().view(B, -1) for y in (y1, y2, y3)]


x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
t = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
ys = []
fa = features(x, ys)
with torch.no_grad():
    fb = features(t)
a, b = torch.cat(fa, dim=1), torch.cat(fb, dim=1)
a.requires_grad_()
loss = ((a - b) ** 2).mean()
loss.backward()
# Piece 1 (the ReLU output: rows with a pointwise) of the lazy gradient.
n0, n1 = fa[0].shape[1], fa[1].shape[1]
rows_adds = xdna_train.mapped_cpu_stats().get("aten::add.rows", {}).get("calls", 0)
piece_sum = (a.grad[:, n0:n0 + n1].view(ys[1].shape) + ys[1]).cpu()
rows_adds = xdna_train.mapped_cpu_stats().get("aten::add.rows", {}).get("calls", 0) - rows_adds
got_grad, got_loss = a.grad.cpu(), loss.cpu()
got_a = a.detach().cpu()
fused = xdna_train.mapped_cpu_stats().get("aten::mean.fused", {}).get("calls", 0)

ref_a = torch.cat([f.detach().cpu() for f in fa], dim=1)
ref_b = torch.cat([f.cpu() for f in fb], dim=1)
ra = ref_a.clone().requires_grad_()
ref_loss = ((ra - ref_b) ** 2).mean()
ref_loss.backward()

cat_ok = torch.equal(got_a, ref_a)
grad_ok = torch.equal(got_grad, ra.grad)
ulp = 2.0 ** (torch.frexp(ref_loss.float()).exponent.item() - 8)
loss_ok = abs(got_loss.float().item() - ref_loss.float().item()) <= 2 * ulp
ref_piece = (got_grad[:, n0:n0 + n1].view(ys[1].shape) + ys[1].detach().cpu())
piece_ok = torch.equal(piece_sum, ref_piece) and rows_adds == 1
ok = cat_ok and grad_ok and loss_ok and fused == 1 and piece_ok
print(f"cat bit-equal {cat_ok}, grad bit-equal {grad_ok}, loss {got_loss.item():.6g} vs {ref_loss.item():.6g}"
      f" ({'OK' if loss_ok else 'off'}), fused means {fused} (want 1), gradient piece rows add"
      f" {'bit-equal' if torch.equal(piece_sum, ref_piece) else 'DIFFERENT'} ({rows_adds} rows adds, want 1)",
      "OK" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
