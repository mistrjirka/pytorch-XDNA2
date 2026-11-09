#!/usr/bin/env python3
"""Hardware check of conv3x3w --fold / --unfold (DMA only): a global pool's
space to depth and its inverse broadcast, bit for bit, every other position
untouched (a sentinel).  fold: full-grid conv output rows of a 128-channel
block -> one row per sample on the 1 x 1 grid (padded pixel 9 b + 4),
pixel (y, x) at channel (y W + x) out_rs / (H W) + the block's offset;
unfold: a sample's row on the 1 x 1 grid (row 9 b, read at a channel
offset) -> every pixel of its full-grid conv output rows.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py, engine copy: DMA only, no core code):
--prepare-only compiles them, without the NPU.
usage: run_conv3x3w_fold_hw.py [--root PROGRAMS] [--prepare-only]
"""
import sys
import numpy as np

import generic_streams as gs

SENT = 0x5A5A
CASES = ((32, 2, 512, 1), (8, 7, 128, 0))  # B, H, C, block
IMAGES = {"copy": {
    **{f"fold{H}": dict(groups=B, wp=H + 2, chunks=2, in_cin=128, out_rs=H * H * C, fold=H) for B, H, C, _ in CASES},
    **{f"unfold{H}": dict(groups=B, wp=H + 2, chunks=2, in_cin=C, out_rs=128, unfold=H) for B, H, C, _ in CASES}}}
hw = gs.session(IMAGES, gs.arguments())
prog = hw.program("fold2")
failures = []


def bo(data):
    return hw.bo(prog, data)


def run(name, targets):
    """targets: argument -> (bo, byte offset). False if the dispatch fails."""
    try:
        hw.run(name, {arg: [target] for arg, target in targets.items()})
    except RuntimeError as error:
        print(name, error, flush=True)
        return False
    return True


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)
for B, H, C, blk in CASES:
    W, wp = H, H + 2
    ip, g = (H + 2) * wp, C  # full-grid rows per sample; a pixel's channel group on the 1 x 1 grid
    rs1 = H * W * C          # 1 x 1 grid row stride (fold output)
    # fold: block blk (128 channels) of the full grid's conv output rows
    xin = rng.integers(0, 0x7F00, (B * ip + 64, 128), dtype=np.uint16)
    out = bo(np.full((B * 9 + 8, rs1), SENT, np.uint16))
    ok = run(f"fold{H}", {0: (bo(xin), 0), 2: (out, blk * 128 * 2)})
    got = hw.get(out, (B * 9 + 8) * rs1 * 2).reshape(-1, rs1)
    want = np.full_like(got, SENT)
    for b in range(B):
        for y in range(H):
            for x in range(W):
                c0 = (y * W + x) * g + blk * 128
                want[9 * b + 4, c0:c0 + 128] = xin[b * ip + y * wp + x]
    check(f"fold {H}x{W} B{B} block {blk}", ok and np.array_equal(got, want), f"{int((got != want).sum())} differ")
    # unfold: the 1 x 1 grid's conv output rows (row 9 b) of C channels, its
    # block blk -> every pixel of the full grid (rows of 128)
    src = rng.integers(0, 0x7F00, (B * 9 + 8, C), dtype=np.uint16)
    out = bo(np.full((B * ip + 64, 128), SENT, np.uint16))
    ok = run(f"unfold{H}", {0: (bo(src), blk * 128 * 2), 2: (out, 0)})
    got = hw.get(out, (B * ip + 64) * 128 * 2).reshape(-1, 128)
    want = np.full_like(got, SENT)
    for b in range(B):
        for y in range(H):
            for x in range(W):
                want[b * ip + y * wp + x] = src[9 * b, blk * 128:blk * 128 + 128]
    check(f"unfold {H}x{W} B{B} block {blk}", ok and np.array_equal(got, want), f"{int((got != want).sum())} differ")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
