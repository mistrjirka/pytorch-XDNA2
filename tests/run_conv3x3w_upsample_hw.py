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

Runs with the system Python (pyxrt).
usage: run_conv3x3w_upsample_hw.py ARTIFACT_DIR
ARTIFACT_DIR holds conv3x3w.xclbin and g8_w18_c2_y16 (--groups 8 --wp 18
--chunks 2 --merge 16), g8_w18_c2_i128_u16 (--groups 8 --wp 18 --chunks 2
--in-cin 128 --split 16), g1_w10_c8_i512_t0-8-0-0-0_p2_e128 (--groups 1 --wp
10 --chunks 8 --in-cin 512 --classes 0,8,0,0,0 --prologue 2 --epilogue 128).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

art = Path(sys.argv[1])
B, H, W, C, SLOPE = 8, 16, 16, 128, 0.2
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, _ = h.geometry(B, Hh, Wh)
REGION = 1 << 28
NAN = 0x7fc0
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / "conv3x3w.xclbin"))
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


def get(b, nbytes):
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(b.read(nbytes, 0), np.uint16).copy()


def run(key, targets):
    w = np.fromfile(art / f"{key}.bin", np.uint32).copy()
    base = targets[0][0][0]
    i = 4
    while i + 11 < len(w):
        if (w[i] & 0xFF) == 0x81 and w[i + 1] == 48:
            arg = int(w[i + 8])
            if arg in targets:
                j, off = divmod(int(w[i + 10]) | (int(w[i + 11]) << 32), REGION)
                t, extra = targets[arg][j]
                v = (t.address() + extra - base.address() + off) & ((1 << 64) - 1)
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
xsb = bo(3, direct_rows(xs, Hh, Wh, 4096))
margin = (wp + 1) * C * 2
ob = bo(5, np.full(m_total * C + 4096 * C, NAN, np.uint16))
regions = [(xsb, ((1 - a) * wph + 1 - b) * C * 2) for a in range(2) for b in range(2)]
run("g8_w18_c2_y16", {0: regions, 2: [(ob, margin)]})
got = valid(get(ob, m_total * C * 2).reshape(-1, C), H, W)
ref = h.bf16_bits(xs.repeat(2, axis=2).repeat(2, axis=3).transpose(0, 2, 3, 1))
diff = int((got != ref).sum())
check("merge as upsample == numpy (bit for bit)", diff == 0, f"{diff} of {ref.size} differ")

# Backward: split of a full-grid gradient, then the identity sum + epilogue.
gx = bf(rng.standard_normal((B, C, H, W), dtype=np.float32))
gxb = bo(3, direct_rows(gx, H, W, 4096))
srows = 2048 + h.WIN_ROWS + 64  # what the identity conv (1 group) reads
sb = bo(5, np.full(srows * 4 * C, NAN, np.uint16))
run("g8_w18_c2_i128_u16", {0: [(gxb, (wp + 1) * C * 2)], 2: [(sb, (wph + 1) * 4 * C * 2)]})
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
gb = bo(5, np.zeros(2048 * C + (wph + 1) * C, np.uint16))
sums = bo(5, np.zeros(2048 * 128, np.uint16))
run("g1_w10_c8_i512_t0-8-0-0-0_p2_e128",
    {0: [(sb, 0)], 1: [(bo(4, np.concatenate(objs + [epi])), 0)], 2: [(gb, gmargin)], 3: [(bo(6, zrows), 0)],
     4: [(sums, 0)]})
gg = h.bf16_value(valid(get(gb, (2048 + wph + 1) * C * 2).reshape(-1, C), Hh, Wh)).astype(np.float64)
s = h.bf16_value(h.bf16_bits(z * bf(sc)[None, :, None, None] + sh[None, :, None, None])).transpose(0, 2, 3, 1)
gsum = gx.astype(np.float64).reshape(B, C, Hh, 2, Wh, 2).sum(axis=(3, 5)).transpose(0, 2, 3, 1)
gref = np.where(s > 0, gsum, SLOPE * gsum)
e = float(np.sqrt(((gg - gref) ** 2).mean() / (gref ** 2).mean()))
check("identity sum + act-backward epilogue vs FP64", e < 0.01, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
