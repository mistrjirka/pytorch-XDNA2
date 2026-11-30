#!/usr/bin/env python3
"""Hardware check of the max mode (conv3x3w --max 1: a max pool as a window
reduce over the conv's taps), each against numpy bit for bit (max and window
index, torch's tie order): a 3x3 stride-2 pad-1 pool on the 2x2 phases as
half-grid rows (the split's layout; classes 1-4, the stride-2 conv's taps), a
3x3 stride-1 pad-1 pool (class 0) and a 2x2 stride-2 pool (--kernel 2).  The
prologue (act(x * scale + shift), LeakyReLU: negative values) runs first and
pads with -inf (header word 6); the input's pads hold NaN (never read raw).
The output rows at padding pixels and past the grid are 0 in both halves
(max_mask), so a conv's dW reads the pool's rows in place.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py, engine max with the prologue: no convolution
code): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_max_hw.py [--root PROGRAMS] [--prepare-only]   (B8 16x16 C64)
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

B, H, W, C, SLOPE = 8, 16, 16, 64, 0.2
NEG_INF = 0xFF80
_, _, GROUPS = h.geometry(B, H, W)
WPH = h.geometry(B, H // 2, W // 2)[0]
STRIDE2 = dict(groups=1, wp=WPH, chunks=4, in_cin=4 * C, classes="0,1,1,1,1", prologue=30, maxp=1)
IMAGES = {"max": {"stride2_k3": STRIDE2, "stride2_k2": dict(STRIDE2, kernel=2),
                  "stride1": dict(groups=GROUPS, wp=h.geometry(B, H, W)[0], chunks=1, in_cin=C, prologue=1, maxp=1)}}
hw = gs.session(IMAGES, gs.arguments())
prog = hw.program("stride1")


bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


# Ties are common in real pools (ReLU zeros); a coarse input makes them so here.
x = bf(np.round(rng.standard_normal((B, C, H, W)).astype(np.float32) * 4) / 4)
sc = bf((rng.standard_normal(C) * 0.3 + 1).astype(np.float32))
sh = (rng.standard_normal(C) * 0.3).astype(np.float32)
z = bf(x * sc[None, :, None, None] + sh[None, :, None, None])
# The prologue applies the slope as an exact FP32 scalar (header flag set by
# prologue_object), rounding only the product to BF16, as torch does.
z = np.maximum(z, bf(z * np.float32(SLOPE)))


def pro_object(height, width):
    o = h.prologue_object(sc, sh, SLOPE, B, height, width)
    o.view(np.uint8)[3096:3100] = np.array([NEG_INF], np.uint32).view(np.uint8)
    return o


def tap_object(first, index):
    o = np.zeros(9216, np.uint8)
    o[0:4] = np.array([1 if first else 0], np.int32).view(np.uint8)
    o[64:192] = np.full(64, h.bf16_bits(np.float32(index)), np.uint16).view(np.uint8)
    return o


def reference(k, s, p):
    zp = np.full((B, C, H + 2 * p, W + 2 * p), -np.inf, np.float32)
    zp[:, :, p:p + H, p:p + W] = z
    ho, wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    win = np.stack([zp[:, :, ky:ky + s * ho:s, kx:kx + s * wo:s] for ky in range(k) for kx in range(k)])
    return win.max(0), win.argmax(0).astype(np.float32)  # argmax: the first max (torch's order)


def compare(name, stream, xin, objs, k, s, p, height, width):
    wp, m_total, groups = h.geometry(B, height, width)
    # Prefilled with 1.0: every row the stream does not write stays nonzero.
    out = hw.bo(prog, np.full(groups * 2048 * 128, 0x3F80, np.uint16))
    hw.run(stream, {0: [(hw.bo(prog, xin), 0)], 1: [(hw.bo(prog, np.concatenate(objs)), 0)], 2: [(out, 0)]})
    raw = hw.get(out, groups * 2048 * 128 * 2)
    y = h.unpack_output(raw, B, height, width, 128)
    mx, ix = reference(k, s, p)
    dm, di = int((y[:, :C] != mx).sum()), int((y[:, C:] != ix).sum())
    check(f"{name} max == numpy", dm == 0, f"{dm} of {mx.size} differ")
    check(f"{name} window index == numpy (first max)", di == 0, f"{di} of {ix.size} differ")
    # Raw row r is padded pixel r + wp + 1: rows at padding pixels or past the
    # grid are 0 in both halves (max_mask), so a dW reads the rows in place.
    q = np.arange(groups * 2048) + wp + 1
    yy, xx = (q % ((height + 2) * wp)) // wp, q % wp
    pad = (q >= m_total) | (yy < 1) | (yy > height) | (xx < 1) | (xx > width)
    dp = int((raw.reshape(-1, 128)[pad] != 0).sum())
    check(f"{name} padding rows are 0", dp == 0, f"{dp} values of {int(pad.sum())} rows nonzero")


# Stride 2: the phases of x as half-grid rows of 4 C (phase 2a + b at (2a + b) C),
# pads NaN; class c + 1 = phase c, half-grid tap (ty, tx) = window (2 ty - 1 + a, 2 tx - 1 + b).
Hh, Wh = H // 2, W // 2
wph, m_half, _ = h.geometry(B, Hh, Wh)
ph_rows = np.full((B, Hh + 2, wph, 4 * C), 0x7fc0, np.uint16)
for a in range(2):
    for b in range(2):
        ph_rows[:, 1:Hh + 1, 1:Wh + 1, (2 * a + b) * C:(2 * a + b + 1) * C] = h.bf16_bits(x[:, :, a::2, b::2].transpose(0, 2, 3, 1))
xin = np.full((2048 + h.WIN_ROWS + 64, 4 * C), 0x7fc0, np.uint16)
xin[:m_half] = ph_rows.reshape(m_half, 4 * C)
HALF = [[(1, 1)], [(1, 0), (1, 1)], [(0, 1), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 1)]]
for name, kk, taps, stream in (("3x3 stride 2", 3, HALF, "stride2_k3"), ("2x2 stride 2", 2, [[(1, 1)]] * 4, "stride2_k2")):
    objs, first = [], True
    for ph, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        objs.append(pro_object(Hh, Wh))
        for ty, tx in taps[ph]:
            ky, kx = (2 * ty - 1 + a, 2 * tx - 1 + b) if kk == 3 else (a, b)
            objs.append(tap_object(first, ky * kk + kx))
            first = False
    compare(name, stream, xin, objs, kk, 2, 1 if kk == 3 else 0, Hh, Wh)

# Stride 1: the full grid's rows (pads NaN), class 0's 9 taps (dy, dx) = window index 3 dy + dx.
wp, m_total, groups = h.geometry(B, H, W)
g = np.full((B, H + 2, wp, C), 0x7fc0, np.uint16)
g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
xin = np.full((groups * 2048 + h.WIN_ROWS + 64, C), 0x7fc0, np.uint16)
xin[:m_total] = g.reshape(m_total, C)
objs = [pro_object(H, W)] + [tap_object(t == 0, t) for t in range(9)]
compare("3x3 stride 1", "stride1", xin, objs, 3, 1, 1, H, W)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
