#!/usr/bin/env python3
"""Hardware check of the max mode (conv3x3w --max 1: a max pool as a window
reduce over the conv's taps), each against numpy bit for bit (max and window
index, torch's tie order): a 3x3 stride-2 pad-1 pool on the 2x2 phases as
half-grid rows (the split's layout; classes 1-4, the stride-2 conv's taps), a
3x3 stride-1 pad-1 pool (class 0) and a 2x2 stride-2 pool (--kernel 2).  The
prologue (act(x * scale + shift), LeakyReLU: negative values) runs first and
pads with -inf (header word 6); the input's pads hold NaN (never read raw).

Runs with the system Python (pyxrt).
usage: run_conv3x3w_max_hw.py ARTIFACT_DIR   (B8 16x16 C64; holds
conv3x3w-stats+coef+max.xclbin and the streams
g1_w10_c4_i256_t0-1-1-1-1_p30_r (--groups 1 --wp 10 --chunks 4 --in-cin 256
--classes 0,1,1,1,1 --prologue 30 --max 1), g2_w18_c1_i64_p_r (--groups 2
--wp 18 --chunks 1 --in-cin 64 --prologue 1 --max 1) and
g1_w10_c4_i256_t0-1-1-1-1_p30_f2_r (the first with --kernel 2), each built
with --program stats+coef+max). Add --selected to check the same streams
built with --engines max --program prologue (no convolution code).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402
from engine_catalogue import select_window_program

art = Path(sys.argv[1])
selection = select_window_program("max", "prologue") if "--selected" in sys.argv[2:] else None
program_suffix = "__" + selection.identity if selection else ""
B, H, W, C, SLOPE = 8, 16, 16, 64, 0.2
NEG_INF = 0xFF80
REGION = 1 << 28
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / (f"conv3x3w-{selection.identity}.xclbin" if selection else "conv3x3w-stats+coef+max.xclbin")))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kern = pyxrt.kernel(ctx, "MLIR_AIE")


def bo(gid, data=None, nbytes=0, instr=False):
    if data is not None:
        nbytes = max(nbytes, np.ascontiguousarray(data).nbytes)
    b = pyxrt.bo(dev, max(nbytes, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only, kern.group_id(gid))
    if data is not None:
        b.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return b


def run(key, targets):
    w = np.fromfile(art / f"{key}{program_suffix}.bin", np.uint32).copy()
    base = targets[0]
    i = 4
    while i + 11 < len(w):  # every DDR patch onto argument 0 (any-BO patching)
        if (w[i] & 0xFF) == 0x81 and w[i + 1] == 48:
            arg = int(w[i + 8])
            if arg in targets:
                off = (int(w[i + 10]) | (int(w[i + 11]) << 32)) % REGION
                v = (targets[arg].address() - base.address() + off) & ((1 << 64) - 1)
                w[i + 8], w[i + 10], w[i + 11] = 0, v & 0xffffffff, v >> 32
            i += 12
        else:
            i += 1
    kern(3, bo(1, w, instr=True), len(w), base, base, base, base, base).wait(20000)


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
z = np.maximum(z, bf(z * bf(np.float32(SLOPE))))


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


def compare(name, key, xin, objs, k, s, p, height, width):
    wp, m_total, groups = h.geometry(B, height, width)
    out = bo(5, nbytes=groups * 2048 * 128 * 2)
    run(key, {0: bo(3, xin), 1: bo(4, np.concatenate(objs)), 2: out})
    out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    y = h.unpack_output(np.frombuffer(out.read(groups * 2048 * 128 * 2, 0), np.uint16).copy(), B, height, width, 128)
    mx, ix = reference(k, s, p)
    dm, di = int((y[:, :C] != mx).sum()), int((y[:, C:] != ix).sum())
    check(f"{name} max == numpy", dm == 0, f"{dm} of {mx.size} differ")
    check(f"{name} window index == numpy (first max)", di == 0, f"{di} of {ix.size} differ")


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
for name, kk, taps, suffix in (("3x3 stride 2", 3, HALF, ""), ("2x2 stride 2", 2, [[(1, 1)]] * 4, "_f2")):
    objs, first = [], True
    for ph, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        objs.append(pro_object(Hh, Wh))
        for ty, tx in taps[ph]:
            ky, kx = (2 * ty - 1 + a, 2 * tx - 1 + b) if kk == 3 else (a, b)
            objs.append(tap_object(first, ky * kk + kx))
            first = False
    compare(name, f"g1_w{wph}_c4_i{4 * C}_t0-1-1-1-1_p30{suffix}_r", xin, objs, kk, 2, 1 if kk == 3 else 0, Hh, Wh)

# Stride 1: the full grid's rows (pads NaN), class 0's 9 taps (dy, dx) = window index 3 dy + dx.
wp, m_total, groups = h.geometry(B, H, W)
g = np.full((B, H + 2, wp, C), 0x7fc0, np.uint16)
g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
xin = np.full((groups * 2048 + h.WIN_ROWS + 64, C), 0x7fc0, np.uint16)
xin[:m_total] = g.reshape(m_total, C)
objs = [pro_object(H, W)] + [tap_object(t == 0, t) for t in range(9)]
compare("3x3 stride 1", f"g{groups}_w{wp}_c1_i{C}_p_r", xin, objs, 3, 1, 1, H, W)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
