#!/usr/bin/env python3
"""Hardware check of the 4x4 stride-2 pad-1 conv (conv3x3w --kernel 4): the
phase run (conv3x3w --phase: act(x * scale + shift) of the input's 2x2
phases as half-grid rows of 4 C channels, checked bit for bit), then the
conv on those rows with the 4x4 tap table (classes 1-4: 4 taps each) and its
bias as a class-0 chunk (one centre tap, a ones prologue; its own source, so
the phase chunks keep their channel offsets), against FP64.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_k4_hw.py ARTIFACT_DIR [B H W C]   (default 8 16 16 64)
ARTIFACT_DIR holds conv3x3w-phase+pool.xclbin, conv3x3w.xclbin and, for B8 16x16
C64: g8_w18_c1_i64_x16 (--groups 8 --wp 18 --chunks 1 --in-cin 64 --phase 16
--program phase+pool) and the conv (128 outputs)
g1_w10_c5_s1x256-4x256_t1-1-1-1-1_p_f4 (--groups 1 --wp 10 --chunks 5
--srcs 1:256,4:256 --classes 1,1,1,1,1 --prologue 1 --kernel 4).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

art = Path(sys.argv[1])
B, H, W, C = (int(v) for v in sys.argv[2:6]) if len(sys.argv) > 5 else (8, 16, 16, 64)
SLOPE, CO = 0.2, 128
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, groups_h = h.geometry(B, Hh, Wh)
per = (Hh + 2) * wph
U = -(-(-(-B * per // 64)) // 32) * 32  # units per row phase (conv3x3w.phase_plan)
REGION = 1 << 28
dev = pyxrt.device(0)
progs = {}


def kernel(program):
    if program not in progs:
        xb = pyxrt.xclbin(str(art / ("conv3x3w.xclbin" if program == "base" else f"conv3x3w-{program}.xclbin")))
        dev.register_xclbin(xb)
        ctx = pyxrt.hw_context(dev, xb.get_uuid())
        progs[program] = (ctx, pyxrt.kernel(ctx, "MLIR_AIE"))
    return progs[program][1]


def bo(k, gid, data=None, nbytes=0, instr=False):
    if data is not None:
        nbytes = max(nbytes, np.ascontiguousarray(data).nbytes)
    b = pyxrt.bo(dev, max(nbytes, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only, k.group_id(gid))
    if data is not None:
        b.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return b


def get(b, nbytes):
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(b.read(nbytes, 0), np.uint16).copy()


def patched(words, targets, base):
    w = words.copy()
    i = 4
    while i + 11 < len(w):
        if (w[i] & 0xFF) == 0x81 and w[i + 1] == 48:
            arg = int(w[i + 8])
            if arg in targets:
                old = int(w[i + 10]) | (int(w[i + 11]) << 32)
                j, off = divmod(old, REGION)
                t, extra = targets[arg][j]
                v = (t.address() + extra - base.address() + off) & ((1 << 64) - 1)
                w[i + 8], w[i + 10], w[i + 11] = 0, v & 0xffffffff, v >> 32
            i += 12
        else:
            i += 1
    return w


def run(key, program, targets):
    k = kernel(program)
    base = targets[0][0][0]
    ins = patched(np.fromfile(art / f"{key}.bin", np.uint32), targets, base)
    k(3, bo(k, 1, ins, instr=True), len(ins), base, base, base, base, base).wait(20000)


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
kp = kernel("phase+pool")
out_rows = U * 64
ob = bo(kp, 5, np.full(out_rows * 4 * C, 0x7fc0, np.uint16))
run(f"g{B}_w{wp}_c{C // 64}_i{C}_x{H}", "phase+pool", {0: [(bo(kp, 3, rows), 0)], 1: [(bo(kp, 4, pro), 0)], 2: [(ob, 0)]})
got = get(ob, out_rows * 4 * C * 2).reshape(out_rows, 4 * C)[:m_half]

# Reference: act(bf16(x * bf16(scale) + shift)) per phase, standard half grid.
z = bf(x * bf(sc)[None, :, None, None] + sh[None, :, None, None])
z = np.maximum(z, bf(z * bf(np.float32(SLOPE))))
ref = np.zeros((B, Hh + 2, wph, 4 * C), np.uint16)
for a in range(2):
    for b in range(2):
        ph = 2 * a + b
        ref[:, 1:Hh + 1, 1:Wh + 1, ph * C:(ph + 1) * C] = h.bf16_bits(z[:, :, a::2, b::2].transpose(0, 2, 3, 1))
ref = ref.reshape(m_half, 4 * C)
diff = int((got != ref).sum())
check("phase stage == numpy (bit for bit, pads 0)", diff == 0, f"{diff} of {ref.size} differ")

# The 4x4 conv on the phase rows: phase (a, b) at half-grid tap rows R4[a],
# columns R4[b], kernel index 2 t - 1 + a (conv3x3w.TAPS4).
R4 = ((1, 2), (0, 1))
n = C // 64
w = bf(rng.standard_normal((CO, C, 4, 4), dtype=np.float32) * np.sqrt(2.0 / (16 * C)))
bias = bf(rng.standard_normal(CO, dtype=np.float32) * 0.5)
enc = lambda m: h.bfp16_encode(h.atb_shuffle(m.astype(np.float32)))
ones = h.prologue_object(np.zeros(64, np.float32), np.ones(64, np.float32), 1.0, B, Hh, Wh)
bmat = np.zeros((64, CO), np.float32)
bmat[0] = bias
objs = [ones, enc(bmat)]
for ph, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
    for c in range(n):
        for ty in R4[a]:
            for tx in R4[b]:
                objs.append(enc(w[:, c * 64:(c + 1) * 64, 2 * ty - 1 + a, 2 * tx - 1 + b].T))
wpk = np.concatenate([o.view(np.uint8) for o in objs])
kb = kernel("base")
xin = np.zeros((groups_h * 2048 + h.WIN_ROWS + 64, 4 * C), np.uint16)
xin[:m_half] = ref
xb = bo(kb, 3, xin)
yb = bo(kb, 5, nbytes=groups_h * 2048 * CO * 2)  # C row r = padded pixel r + wp + 1 (unpack_output)
run(f"g{groups_h}_w{wph}_c{4 * n + 1}_s1x{4 * C}-{4 * n}x{4 * C}_t1-{n}-{n}-{n}-{n}_p_f4", "base",
    {0: [(xb, 0), (xb, 0)], 1: [(bo(kb, 4, wpk), 0)], 2: [(yb, 0)]})
y = h.unpack_output(get(yb, groups_h * 2048 * CO * 2), B, Hh, Wh, CO)
zp = np.zeros((B, C, H + 2, W + 2))
zp[:, :, 1:-1, 1:-1] = h.bf16_value(h.bf16_bits(z))
yref = np.zeros((B, CO, Hh, Wh)) + bias[None, :, None, None]
for ky in range(4):
    for kx in range(4):
        yref += np.einsum("bchw,oc->bohw", zp[:, :, ky:ky + H - 1:2, kx:kx + W - 1:2], w[:, :, ky, kx], optimize=True)
e = float(np.sqrt(((y - yref) ** 2).mean() / (yref ** 2).mean()))
check("4x4 stride-2 conv + bias on the phase rows vs FP64", e < 0.02, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
