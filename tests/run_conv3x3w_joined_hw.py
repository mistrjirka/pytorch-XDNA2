#!/usr/bin/env python3
"""Selected programs: a sum without conv code, and sum/copy -> conv stages
sharing one program and one joined submission. Repeated runs check barrier and
runtime-parameter reset. Compare real arithmetic, not only kernel declarations.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_joined_hw.py [--root PROGRAMS] [--prepare-only]
"""
import json
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

B, H, W, C = 8, 16, 16, 64
wp, total, groups = h.geometry(B, H, W)
SUM = dict(groups=1, wp=wp, chunks=1, srcs="1:64,1:64", add=2)
IDENTITY = dict(groups=groups, wp=wp, chunks=1, in_cin=C, classes="0,1,0,0,0", prologue=2)
IMAGES = {"sum": {"sum": SUM},
          # The fold (DMA only) and the sums share the conv's image: a
          # DMA-only stage must not leave cores waiting before the next one.
          "joined": {"sum_p": dict(SUM, prologue=1), "identity": IDENTITY,
                     "fold": dict(groups=B, wp=4, chunks=1, in_cin=C, out_rs=4 * C, fold=2),
                     "fold_identity": dict(IDENTITY, groups=1, wp=3, in_cin=4 * C)}}
hw = gs.session(IMAGES, gs.arguments())
bo, get, program = hw.bo, hw.get, hw.program
rng = np.random.default_rng(0)
bf = lambda x: h.bf16_value(h.bf16_bits(np.asarray(x, np.float32)))
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def direct(x, nrows):
    b, c, hh, ww = x.shape
    rows = np.zeros((nrows, c), np.uint16)
    grid = rows[:b * (hh + 2) * (ww + 2)].reshape(b, hh + 2, ww + 2, c)
    grid[:, 1:hh + 1, 1:ww + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    return rows


def run_joined(stages):
    """Every stage bound, then one submission on their (shared) image."""
    base = stages[0][1][0][0][0]
    prog = program(stages[0][0])
    prog.dispatch(gs.join([prog.words(hw.streams[name], targets, base) for name, targets in stages]), base)


a, b = (bf(rng.standard_normal((B, C, H, W), dtype=np.float32)) for _ in range(2))
nrows = 4096 + h.WIN_ROWS + 64
margin = (wp + 1) * C * 2
w = np.zeros((128, C, 3, 3), np.float32)
w[np.arange(C), np.arange(C), 1, 1] = 1
center = h.pack_weights(w, 1)[4 * h.PROLOGUE_OBJ:5 * h.PROLOGUE_OBJ]
for name, pro in (("sum", False), ("sum_p", True)):
    k = program(name)
    xa, xb = bo(k, direct(a, nrows)), bo(k, direct(b, nrows))
    summed = bo(k, np.zeros((nrows, C), np.uint16))
    if pro:
        pa = h.prologue_object(np.full(C, .5, np.float32), np.full(C, .125, np.float32), 1., B, H, W)
        pb = h.prologue_object(np.full(C, .25, np.float32), np.full(C, -.0625, np.float32), 1., B, H, W)
        weights = bo(k, np.concatenate([pa, pb]))
        expected = bf(bf(a * .5 + .125) + bf(b * .25 - .0625))
    else:
        weights = bo(k, np.zeros(9216, np.uint8))
        expected = bf(a + b)
    stages = [(name, {0: [(xa, 0), (xb, 0)], 1: [(weights, 0)], 2: [(summed, margin)]})]
    if pro:
        identity = h.prologue_object(np.ones(C, np.float32), np.zeros(C, np.float32), 1., B, H, W)
        output = bo(k, np.zeros((groups * 2048, 128), np.uint16))
        stages.append(("identity", {0: [(summed, 0)], 1: [(bo(k, np.concatenate([identity, center])), 0)],
                                    2: [(output, 0)]}))
    for repetition in range(3):
        run_joined(stages)
        rows = get(summed, nrows * C * 2).reshape(nrows, C)
        got = h.bf16_value(rows[:total].reshape(B, H + 2, wp, C)[:, 1:H + 1, 1:W + 1]).transpose(0, 3, 1, 2)
        check(f"{name} repeat {repetition}", np.array_equal(got, expected))
        if pro:
            got = h.unpack_output(get(output, groups * 2048 * 128 * 2), B, H, W, 128)[:, :C]
            error = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
            check(f"joined sum -> conv repeat {repetition}", error < .02, f"relative error {error:.4g}")
    report = json.loads((hw.streams[name].directory / "program.resources.json").read_text())
    if not pro:
        check("sum image has no conv or coef kernel", all(
            not any("matmul_window" in s or "coef_chunk" in s for s in core["symbols"]) for core in report["cores"]))

# Only the first pixel's channel group is read by this identity conv (the
# fold is tested fully in run_conv3x3w_fold_hw.py).
k = program("fold")
xx = bf(rng.standard_normal((B, C, 2, 2), dtype=np.float32))
source = bo(k, direct(xx, B * 16 + 64))
folded = bo(k, np.zeros((2048 + h.WIN_ROWS + 64, 4 * C), np.uint16))
identity = h.prologue_object(np.ones(C, np.float32), np.zeros(C, np.float32), 1., B, 1, 1)
output = bo(k, np.zeros((2048, 128), np.uint16))
stages = [("fold", {0: [(source, 5 * C * 2)], 2: [(folded, 0)]}),
          ("fold_identity", {0: [(folded, 0)], 1: [(bo(k, np.concatenate([identity, center])), 0)],
                             2: [(output, 0)]})]
for repetition in range(3):
    run_joined(stages)
    got = h.unpack_output(get(output, 2048 * 128 * 2), B, 1, 1, 128)[:, :C, 0, 0]
    reference = xx[:, :, 0, 0]
    error = float(np.linalg.norm(got - reference) / np.linalg.norm(reference))
    check(f"joined fold -> conv repeat {repetition}", error < .02, f"relative error {error:.4g}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
