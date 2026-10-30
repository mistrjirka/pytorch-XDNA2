#!/usr/bin/env python3
"""Hardware check of conv3x3w --phase (space to depth for a stride-2
consumer, on the NPU) and of the stride-2 conv reading its output directly:
full-grid rows of a C-channel tensor -> act(x * scale + shift) of its four 2x2
phases as standard half-grid rows of 4 C channels (phase 2a + b at channels
(2a + b) C, pads 0) -> conv 3x3 stride 2 (tap classes 1-4, direct input).
Phase output against numpy bit for bit; the conv against FP64.

Runs with the system Python (pyxrt). Add --selected to build the phase
and convolution consumers from independent selected-engine programs.
usage: run_conv3x3w_phase_hw.py ARTIFACT_DIR [B H W C]   (default 8 16 16 128)
ARTIFACT_DIR holds conv3x3w-phase+pool.xclbin, conv3x3w.xclbin and, for B8 16x16
C128: g8_w18_c2_i128_x16 (--groups 8 --wp 18 --chunks 2 --in-cin 128
--phase 16 --program phase+pool) and the stride-2 conv (128 outputs)
g1_w10_c8_i512_t0-2-2-2-2 (--groups 1 --wp 10 --chunks 8 --in-cin 512
--classes 0,2,2,2,2).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402
from engine_catalogue import select_window_program

selected = "--selected" in sys.argv[2:]
selections = {"phase+pool": select_window_program("phase", "none"),
              "base": select_window_program("conv", "none")}

art = Path(sys.argv[1])
B, H, W, C = (int(v) for v in sys.argv[2:6]) if len(sys.argv) > 5 else (8, 16, 16, 128)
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
        image = (f"conv3x3w-{selections[program].identity}.xclbin" if selected else
                 "conv3x3w.xclbin" if program == "base" else f"conv3x3w-{program}.xclbin")
        xb = pyxrt.xclbin(str(art / image))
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
    suffix = "__" + selections[program].identity if selected else ""
    ins = patched(np.fromfile(art / f"{key}{suffix}.bin", np.uint32), targets, base)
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
kb = kernel("base")
xin = np.zeros((groups_h * 2048 + h.WIN_ROWS + 64, 4 * C), np.uint16)
xin[:m_half] = ref
yb = bo(kb, 5, nbytes=groups_h * 2048 * CO * 2)  # C row r = padded pixel r + wp + 1 (unpack_output)
run(f"g{groups_h}_w{wph}_c{4 * C // 64}_i{4 * C}_t0-{C // 64}-{C // 64}-{C // 64}-{C // 64}", "base",
    {0: [(bo(kb, 3, xin), 0)], 1: [(bo(kb, 4, wpk), 0)], 2: [(yb, 0)]})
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
