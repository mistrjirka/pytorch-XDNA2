#!/usr/bin/env python3
"""Hardware check of the plain window conv: several shapes, compared with an
FP32 conv of the same bf16 inputs (bfp16 weights: ~1.2 % relative RMS).

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_plain_hw.py [--root PROGRAMS] [--prepare-only]
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

# (B, H, W, Cin): one 128-channel output block each; 256 inputs read 4 chunks.
SHAPES = [(8, 16, 16, 128), (40, 9, 9, 256), (4, 36, 36, 64)]


def plan(B, H, W, Cin):
    wp, total, groups = h.geometry(B, H, W)
    return wp, total, groups, dict(groups=groups, wp=wp, chunks=-(-Cin // h.K_STEP), in_cin=Cin)


IMAGES = {"conv": {f"b{B}_h{H}_w{W}_c{Cin}": plan(B, H, W, Cin)[3] for B, H, W, Cin in SHAPES}}
hw = gs.session(IMAGES, gs.arguments())
bo, get, run, program = hw.bo, hw.get, hw.run, hw.program
rng = np.random.default_rng(0)
bf = lambda x: h.bf16_value(h.bf16_bits(np.asarray(x, np.float32)))
failures = []
for B, H, W, Cin in SHAPES:
    name = f"b{B}_h{H}_w{W}_c{Cin}"
    wp, total, groups, options = plan(B, H, W, Cin)
    rows = groups * h.GROUP_OUT_ROWS + h.WIN_ROWS + wp + 1
    x = rng.standard_normal((B, Cin, H, W), dtype=np.float32)
    x = bf(np.where(x > 0, x, 0.2 * x))
    w = bf(rng.standard_normal((128, Cin, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * Cin)))
    r = np.zeros((rows, Cin), np.uint16)
    g = np.zeros((B, H + 2, wp, Cin), np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    r[:total] = g.reshape(total, Cin)
    k = program(name)
    out = bo(k, np.zeros(rows * 128, np.uint16))
    run(name, {0: [(bo(k, r), 0)], 1: [(bo(k, h.pack_weights(w, options["chunks"])), 0)],
               2: [(out, (wp + 1) * 128 * 2)]})
    y = h.bf16_value(get(out, rows * 128 * 2).reshape(rows, 128)[:total]).reshape(B, H + 2, wp, 128)
    y = y[:, 1:H + 1, 1:W + 1].transpose(0, 3, 1, 2)
    xp = np.zeros((B, Cin, H + 2, W + 2), np.float32)
    xp[:, :, 1:-1, 1:-1] = x
    ref = sum(np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
              for dy in range(3) for dx in range(3))
    err = float(np.sqrt(((y - ref) ** 2).mean() / (ref ** 2).mean()))
    ok = err < 0.02
    print(f"{name}: rel RMS {100 * err:.2f}% {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        failures.append(name)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
