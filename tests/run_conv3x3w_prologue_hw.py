#!/usr/bin/env python3
"""Hardware check of the window prologue (--prologue 1) on direct input rows.

The prologue stream reads raw x and applies LeakyReLU(x * scale + shift) on
the core. It must match the plain stream on the host-transformed input (both
BFP16 convs, so within the rounding of the bf16 scale) and an FP32 conv of
that input. The input's padding rows are zero, so this also checks that the
prologue zeroes padding positions again after the affine (else affine(0) =
shift would leak into the border).

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_prologue_hw.py [--root PROGRAMS] [--prepare-only]   (B8 16x16, 128 -> 128)
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

B, H, W, C, SLOPE = 8, 16, 16, 128, 0.2
wp, m_total, groups = h.geometry(B, H, W)
PLAIN = dict(groups=groups, wp=wp, chunks=2, in_cin=C)
IMAGES = {"conv": {"plain": PLAIN, "prologue": dict(PLAIN, prologue=1)}}
hw = gs.session(IMAGES, gs.arguments())
bo, get, run, program = hw.bo, hw.get, hw.run, hw.program

bf = lambda x: h.bf16_value(h.bf16_bits(np.asarray(x, np.float32)))
rng = np.random.default_rng(0)
rows = groups * h.GROUP_OUT_ROWS + h.WIN_ROWS + wp + 1
margin = (wp + 1) * C * 2
valid = np.zeros((B, H + 2, wp), bool)
valid[:, 1:H + 1, 1:W + 1] = True
valid = valid.reshape(-1)


def direct_rows(t):
    r = np.zeros((rows, t.shape[1]), np.uint16)
    g = np.zeros((B, H + 2, wp, t.shape[1]), np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(t.transpose(0, 2, 3, 1))
    r[:m_total] = g.reshape(m_total, t.shape[1])
    return r


def conv_rows(x, w):
    xp = np.zeros((B, x.shape[1], H + 2, W + 2))
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((B, w.shape[0], H, W))
    for dy in range(3):
        for dx in range(3):
            out += np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    g = np.zeros((B, H + 2, wp, w.shape[0]))
    g[:, 1:H + 1, 1:W + 1] = out.transpose(0, 2, 3, 1)
    return g.reshape(m_total, w.shape[0])


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))


x = bf(rng.standard_normal((B, C, H, W), dtype=np.float32) * 2 + 0.5)
w = bf(rng.standard_normal((C, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
scale = (rng.standard_normal(C) * 0.5 + 1).astype(np.float32)
shift = (rng.standard_normal(C) * 0.5).astype(np.float32)
# Eager XDNA: BatchNorm in fp32 rounded to bf16, then LeakyReLU in bf16.
z = bf(x * scale[None, :, None, None] + shift[None, :, None, None])
z = bf(np.maximum(z, bf(z * SLOPE)))
objects = [h.prologue_object(scale[c * 64:(c + 1) * 64], shift[c * 64:(c + 1) * 64], SLOPE, B, H, W)
           for c in range(2)]
wpk = h.pack_weights(w, 2)
nbytes = rows * C * 2
outputs = {}
k = program("plain")
for name, xin, weights in (("plain", z, wpk), ("prologue", x, h.with_prologue(wpk, 2, objects))):
    out = bo(k, np.zeros(nbytes // 2, np.uint16))
    run(name, {0: [(bo(k, direct_rows(xin)), 0)], 1: [(bo(k, weights), 0)], 2: [(out, margin)]})
    outputs[name] = h.bf16_value(get(out, nbytes).reshape(-1, C)[:m_total])[valid]
ref = conv_rows(z, w)[valid]
y0, y1 = outputs["plain"], outputs["prologue"]
ok = rel(y1, ref) < 0.02 and rel(y1, y0) < 0.01
print(f"prologue conv: rel RMS vs FP32 {100 * rel(y1, ref):.2f}% (plain {100 * rel(y0, ref):.2f}%), "
      f"vs plain {100 * rel(y1, y0):.2f}% {'OK' if ok else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
