#!/usr/bin/env python3
"""Hardware check of conv3x3w --phase (space to depth for a stride-2
consumer, on the NPU) and of the stride-2 conv reading its output directly:
full-grid rows of a C-channel tensor -> act(x * scale + shift) of its four 2x2
phases as standard half-grid rows of 4 C channels (phase 2a + b at channels
(2a + b) C, pads 0) -> conv 3x3 stride 2 (tap classes 1-4, direct input).
Phase output against numpy bit for bit; the conv against FP64.

Runs with the system Python (pyxrt) on generic program images
(tests/generic_streams.py; the phase run and the convolution on independent
selected-engine images): --prepare-only compiles them, without the NPU.
usage: run_conv3x3w_phase_hw.py [--root PROGRAMS] [--prepare-only] [B H W C]   (default 8 16 16 128)
"""
import sys
import numpy as np

import generic_streams as gs
import conv3x3w_host as h  # noqa: E402  (generic_streams puts the designs on the path)

args = gs.arguments(lambda p: p.add_argument("shape", nargs="*", type=int, default=[8, 16, 16, 128]))
B, H, W, C = args.shape
SLOPE, CO = 0.2, 128
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, groups_h = h.geometry(B, Hh, Wh)
per = (Hh + 2) * wph
U = -(-(-(-B * per // 64)) // 32) * 32  # units per row phase (conv3x3w.phase_plan)
n = C // 64
IMAGES = {"phase": {"phase": dict(groups=B, wp=wp, chunks=n, in_cin=C, phase=H)},
          "conv": {"conv": dict(groups=groups_h, wp=wph, chunks=4 * n, in_cin=4 * C, classes=f"0,{n},{n},{n},{n}")}}
hw = gs.session(IMAGES, args)
bo, get, run, program = hw.bo, hw.get, hw.run, hw.program


bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


x = bf(rng.standard_normal((B, C, H, W), dtype=np.float32))
sc = (rng.standard_normal(C) * 0.5 + 1).astype(np.float32)
sh = (rng.standard_normal(C) * 0.5).astype(np.float32)
rows = np.zeros((m_total + 4096, C), np.uint16)
g = np.zeros((B, H + 2, wp, C), np.uint16)
g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
g[:, 0], g[:, :, 0] = 0x7fc0, 0x7fc0  # NaN in pads: the stage must not read them
rows[:m_total] = g.reshape(m_total, C)
pro = np.concatenate([h.prologue_object(sc[c * 64:(c + 1) * 64], sh[c * 64:(c + 1) * 64], SLOPE, B, H, W)
                      for c in range(C // 64)])
kp = program("phase")
out_rows = U * 64
ob = bo(kp, np.full(out_rows * 4 * C, 0x7fc0, np.uint16))
run("phase", {0: [(bo(kp, rows), 0)], 1: [(bo(kp, pro), 0)], 2: [(ob, 0)]})
got = get(ob, out_rows * 4 * C * 2).reshape(out_rows, 4 * C)[:m_half]

# Reference: act(bf16(x * bf16(scale) + shift)) per phase, standard half grid.
z = bf(x * bf(sc)[None, :, None, None] + sh[None, :, None, None])
# The prologue applies the slope as an exact FP32 scalar (header flag set by
# prologue_object), rounding only the product to BF16, as torch does.
z = np.maximum(z, bf(z * np.float32(SLOPE)))
ref = np.zeros((B, Hh + 2, wph, 4 * C), np.uint16)
for a in range(2):
    for b in range(2):
        ph = 2 * a + b
        ref[:, 1:Hh + 1, 1:Wh + 1, ph * C:(ph + 1) * C] = h.bf16_bits(z[:, :, a::2, b::2].transpose(0, 2, 3, 1))
ref = ref.reshape(m_half, 4 * C)
diff = int((got != ref).sum())
check("phase stage == numpy (bit for bit, pads 0)", diff == 0, f"{diff} of {ref.size} differ")

# Stride-2 conv reading the phase rows directly.
K2 = ((-1, 1), (0, 2))
TAPS = (((1, 1),), ((1, 0), (1, 1)), ((0, 1), (1, 1)), ((0, 0), (0, 1), (1, 0), (1, 1)))
w = bf(rng.standard_normal((CO, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
wk = []
for ph, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
    for c in range(C // 64):
        for ty, tx in TAPS[ph]:
            wk.append(w[:, c * 64:(c + 1) * 64, K2[a][ty], K2[b][tx]].T)
wpk = h.bfp16_encode(h.atb_shuffle(np.concatenate(wk).astype(np.float32)))
kb = program("conv")
xin = np.zeros((groups_h * 2048 + h.WIN_ROWS + 64, 4 * C), np.uint16)
xin[:m_half] = ref
yb = bo(kb, nbytes=groups_h * 2048 * CO * 2)  # C row r = padded pixel r + wp + 1 (unpack_output)
run("conv", {0: [(bo(kb, xin), 0)], 1: [(bo(kb, wpk), 0)], 2: [(yb, 0)]})
y = h.unpack_output(get(yb, groups_h * 2048 * CO * 2), B, Hh, Wh, CO)
zp = np.zeros((B, C, H + 2, W + 2))
zp[:, :, 1:-1, 1:-1] = h.bf16_value(h.bf16_bits(z))
yref = np.zeros((B, CO, Hh, Wh))
for dy in range(3):
    for dx in range(3):
        yref += np.einsum("bchw,oc->bohw", zp[:, :, dy:dy + H:2, dx:dx + W:2], w[:, :, dy, dx], optimize=True)
e = float(np.sqrt(((y - yref) ** 2).mean() / (yref ** 2).mean()))
check("stride-2 conv on the phase rows vs FP64", e < 0.02, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
