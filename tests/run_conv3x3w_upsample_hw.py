#!/usr/bin/env python3
"""Hardware check of the nearest 2x upsample's NPU pieces (conv3x3w):
forward: --merge with its 4 phase sources on one half-grid tensor (each
region based so phase (a, b) reads pixel (y, x)) = the upsample as full-grid
direct rows, bit for bit;
backward: --split (space to depth: the 4 phases of a full-grid tensor as
half-grid rows of 4 C channels), bit for bit, then the identity conv summing
the phases (weights [I I I I], class 1, identity prologue zeroing the
unwritten pads) with the act-backward epilogue (LeakyReLU mask of the
activation input), against FP64 within the conv's bfp16 input rounding.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_upsample_hw.py [--root PROGRAMS] [--prepare-only]
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

B, H, W, C, SLOPE = 8, 16, 16, 128, 0.2
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, _ = h.geometry(B, Hh, Wh)
NAN = 0x7fc0
IMAGES = {"upsample": {
    "merge": dict(groups=B, wp=wp, chunks=C // 64, merge=H),
    "split": dict(groups=B, wp=wp, chunks=C // 64, in_cin=C, split=H),
    "sum": dict(groups=1, wp=wph, chunks=8, in_cin=4 * C, classes="0,8,0,0,0", prologue=2, epilogue=128)}}
hw = gs.session(IMAGES, gs.arguments())
prog = hw.program("merge")
get, run = hw.get, hw.run


def bo(data=None, nbytes=0):
    return hw.bo(prog, data, nbytes)


bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def direct_rows(t, hh, ww, extra):
    """NCHW -> padded-grid rows from padded row 0 (pads NaN: never read)."""
    w2 = ww + 2
    g = np.full((t.shape[0], hh + 2, w2, t.shape[1]), NAN, np.uint16)
    g[:, 1:hh + 1, 1:ww + 1] = h.bf16_bits(t.transpose(0, 2, 3, 1))
    return np.concatenate([g.reshape(-1, t.shape[1]), np.full((extra, t.shape[1]), NAN, np.uint16)])


def valid(rows, hh, ww):
    """Padded-grid rows from padded row 0 -> (B, hh, ww, c) valid pixels."""
    return rows[:B * (hh + 2) * (ww + 2)].reshape(B, hh + 2, ww + 2, -1)[:, 1:hh + 1, 1:ww + 1]


# Forward: upsample of a half-grid tensor by the merge.
xs = bf(rng.standard_normal((B, C, Hh, Wh), dtype=np.float32))
xsb = bo(direct_rows(xs, Hh, Wh, 4096))
margin = (wp + 1) * C * 2
ob = bo(np.full(m_total * C + 4096 * C, NAN, np.uint16))
regions = [(xsb, ((1 - a) * wph + 1 - b) * C * 2) for a in range(2) for b in range(2)]
run("merge", {0: regions, 2: [(ob, margin)]})
got = valid(get(ob, m_total * C * 2).reshape(-1, C), H, W)
ref = h.bf16_bits(xs.repeat(2, axis=2).repeat(2, axis=3).transpose(0, 2, 3, 1))
diff = int((got != ref).sum())
check("merge as upsample == numpy (bit for bit)", diff == 0, f"{diff} of {ref.size} differ")

# Backward: split of a full-grid gradient, then the identity sum + epilogue.
gx = bf(rng.standard_normal((B, C, H, W), dtype=np.float32))
gxb = bo(direct_rows(gx, H, W, 4096))
srows = 2048 + h.WIN_ROWS + 64  # what the identity conv (1 group) reads
sb = bo(np.full(srows * 4 * C, NAN, np.uint16))
run("split", {0: [(gxb, (wp + 1) * C * 2)], 2: [(sb, (wph + 1) * 4 * C * 2)]})
srows_got = get(sb, srows * 4 * C * 2).reshape(-1, 4 * C)
ph_ref = np.concatenate([h.bf16_bits(gx[:, :, a::2, b::2].transpose(0, 2, 3, 1)) for a in range(2) for b in range(2)],
                        axis=3)
diff = int((valid(srows_got, Hh, Wh) != ph_ref).sum())
check("split == numpy (bit for bit)", diff == 0, f"{diff} of {ph_ref.size} differ")

# Identity sum of the 4 phases with the LeakyReLU-backward epilogue: mask of
# act(z * sc + sh) from the activation input z (half-grid direct rows).
z = bf(rng.standard_normal((B, C, Hh, Wh), dtype=np.float32))
sc = (rng.standard_normal(C) * 0.5 + 1).astype(np.float32)
sh = (rng.standard_normal(C) * 0.5).astype(np.float32)
zrows = np.zeros((srows, C), np.uint16)
zrows[:m_half] = direct_rows(z, Hh, Wh, 0)
zrows[:m_half][zrows[:m_half] == NAN] = 0
OBJ = h.PROLOGUE_OBJ
wid = np.zeros((C, C, 3, 3), np.float32)
wid[np.arange(C), np.arange(C), 1, 1] = 1
cen = h.pack_weights(wid, 2)
idn_pro = h.prologue_object(np.ones(64, np.float32), np.zeros(64, np.float32), 1.0, B, Hh, Wh)
objs = []
for q in range(8):
    objs += [idn_pro, cen[(q % 2 * 9 + 4) * OBJ:(q % 2 * 9 + 5) * OBJ]]
epi = np.zeros(OBJ, np.uint8)
for hf in range(2):
    o = h.prologue_object(sc[hf * 64:(hf + 1) * 64], sh[hf * 64:(hf + 1) * 64], SLOPE, B, Hh, Wh)
    epi[hf * 4096:hf * 4096 + 3104] = o[:3104]
gmargin = (wph + 1) * C * 2
gb = bo(np.zeros(2048 * C + (wph + 1) * C, np.uint16))
sums = bo(np.zeros(2048 * 128, np.uint16))
run("sum",
    {0: [(sb, 0)], 1: [(bo(np.concatenate(objs + [epi])), 0)], 2: [(gb, gmargin)], 3: [(bo(zrows), 0)],
     4: [(sums, 0)]})
gg = h.bf16_value(valid(get(gb, (2048 + wph + 1) * C * 2).reshape(-1, C), Hh, Wh)).astype(np.float64)
s = h.bf16_value(h.bf16_bits(z * bf(sc)[None, :, None, None] + sh[None, :, None, None])).transpose(0, 2, 3, 1)
gsum = gx.astype(np.float64).reshape(B, C, Hh, 2, Wh, 2).sum(axis=(3, 5)).transpose(0, 2, 3, 1)
gref = np.where(s > 0, gsum, SLOPE * gsum)
e = float(np.sqrt(((gg - gref) ** 2).mean() / (gref ** 2).mean()))
check("identity sum + act-backward epilogue vs FP64", e < 0.01, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
