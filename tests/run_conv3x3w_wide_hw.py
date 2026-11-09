#!/usr/bin/env python3
"""Hardware check of a wide grid (W > 64): direct-input conv3x3w streams read
each core's window as 3 segments of 66 rows at stride wp (conv3x3w.py
`wide`).  Input rows hold junk in every padding position, so the prologue
(LeakyReLU(x * scale + shift)) must find the padding rows in the segments.
Against numpy on the same bf16 inputs; a 16x16 grid (one window) as control.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_wide_hw.py [--root PROGRAMS] [--prepare-only]
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

SLOPE = 0.2
CASES = ((8, 16, 16, 128), (2, 96, 96, 128), (2, 96, 96, 64))  # B, H, W, C


def stream(B, H, W, C):
    wp, _, groups = h.geometry(B, H, W)
    narrow = C == 64
    return dict(groups=groups + (groups % 2 if narrow else 0), wp=wp, chunks=C // 64, in_cin=C, prologue=1,
                **({"narrow": 1} if narrow else {}))


IMAGES = {"conv": {f"B{B}_{H}x{W}_C{C}": stream(B, H, W, C) for B, H, W, C in CASES}}
hw = gs.session(IMAGES, gs.arguments())
prog = hw.program(next(iter(IMAGES["conv"])))
bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


for B, H, W, C in CASES:
    wp, m_total, groups = h.geometry(B, H, W)
    narrow = C == 64
    groups += groups % 2 if narrow else 0
    chunks = C // 64
    key = f"B{B}_{H}x{W}_C{C}"
    span = 2 * wp + 66 if wp > 66 else h.WIN_ROWS
    rows = groups * h.GROUP_OUT_ROWS + span + wp + 1
    x = bf(rng.standard_normal((B, C, H, W), dtype=np.float32))
    w = bf(rng.standard_normal((C, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
    scale = bf(rng.uniform(0.5, 1.5, C).astype(np.float32))
    shift = bf(rng.uniform(-0.5, 0.5, C).astype(np.float32))
    # Direct rows (buffer row q = padded grid row q), junk 3.0 in every padding position.
    g = np.full((B, H + 2, wp, C), h.bf16_bits(np.array([3.0], np.float32))[0], np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    xin = np.zeros((rows, C), np.uint16)
    xin[:m_total] = g.reshape(m_total, C)
    objs = [h.prologue_object(scale[c * 64:(c + 1) * 64], shift[c * 64:(c + 1) * 64], SLOPE, B, H, W)
            for c in range(chunks)]
    wb = h.with_prologue(h.pack_weights(w, chunks), chunks, objs)
    out = hw.bo(prog, np.full(rows * C, 0x7fc0, np.uint16))
    margin = (wp + 1) * C * 2
    hw.run(key, {0: [(hw.bo(prog, xin), 0)], 1: [(hw.bo(prog, wb), 0)], 2: [(out, margin)]})
    got = h.bf16_value(hw.get(out, rows * C * 2)).reshape(-1, C)[:m_total].reshape(B, H + 2, wp, C)  # row q = padded pixel q
    got = got[:, 1:H + 1, 1:W + 1].transpose(0, 3, 1, 2)
    a = x * scale[None, :, None, None] + shift[None, :, None, None]
    a = bf(np.maximum(a, SLOPE * a))
    ap = np.zeros((B, C, H + 2, W + 2))
    ap[:, :, 1:-1, 1:-1] = a
    ref = np.zeros((B, C, H, W))
    for dy in range(3):
        for dx in range(3):
            ref += np.einsum("bchw,oc->bohw", ap[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    e = float(np.sqrt((np.nan_to_num(got - ref, nan=1e3) ** 2).mean() / (ref ** 2).mean()))
    check(f"{key} (B{B} {H}x{W} C{C}) prologue conv vs numpy", e < 0.02, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
