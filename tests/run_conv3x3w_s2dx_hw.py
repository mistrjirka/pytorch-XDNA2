#!/usr/bin/env python3
"""Hardware check of a stride-2 conv's dX on the NPU: dY (half-grid rows,
junk in the padding rows) -> 4 phase convs (tap classes 1-4, each chunk with
the identity prologue, which zeroes the padding rows) -> conv3x3w --merge
(DMA depth to space) -> full-grid conv output rows of dX.  dX against FP64;
every real pixel written.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_s2dx_hw.py ARTIFACT_DIR [B H W C O [ds]]   (default 8 16 16 64 128)
ds: add a 1x1 stride-2 shortcut's dX (resnet's downsample block: its dY2 as
more class-1 chunks of phase (0, 0)'s conv, key ..._s2x128-2x128_t0-4-0-0-0_p2).
ARTIFACT_DIR holds conv3x3w.xclbin and, for the default shape (C 64 => narrow
phase convs, groups rounded up to even): g2_w10_c2_i128_t0-2-0-0-0_p2_n,
..._t0-0-2-0-0_p4_n, ..._t0-0-0-2-0_p8_n, ..._t0-0-0-0-2_p16_n (--groups 2
--wp 10 --chunks 2 --in-cin 128 --classes ... --prologue 2^(ph+1) --narrow 1)
and the merge g8_w18_c1_y16 (--groups 8 --wp 18 --chunks 1 --merge 16).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

art = Path(sys.argv[1])
B, H, W, C, O = (int(v) for v in sys.argv[2:7]) if len(sys.argv) > 6 else (8, 16, 16, 64, 128)
DS = len(sys.argv) > 7 and sys.argv[7] == "ds"
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, groups_h = h.geometry(B, Hh, Wh)
narrow = C == 64
groups_h += groups_h % 2 if narrow else 0
REGION = 1 << 28  # bytes: SRC_REGION elements
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / "conv3x3w.xclbin"))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kern = pyxrt.kernel(ctx, "MLIR_AIE")


def bo(data=None, nbytes=0, gid=3, instr=False):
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


def run(key, targets):
    base = targets[0][0][0]
    ins = patched(np.fromfile(art / f"{key}.bin", np.uint32), targets, base)
    kern(3, bo(ins, gid=1, instr=True), len(ins), base, base, base, base, base).wait(20000)


bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))
TAPS = (((1, 1),), ((1, 0), (1, 1)), ((0, 1), (1, 1)), ((0, 0), (0, 1), (1, 0), (1, 1)))
K2 = ((-1, 1), (0, 2))
dy = bf(rng.standard_normal((B, O, Hh, Wh), dtype=np.float32))
w = bf(rng.standard_normal((O, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * O)))
dy2 = bf(rng.standard_normal((B, O, Hh, Wh), dtype=np.float32))
w2 = bf(rng.standard_normal((O, C), dtype=np.float32) * np.sqrt(2.0 / O))
# dY rows (padded half-grid order) with junk in the padding rows.
g = np.full((B, Hh + 2, wph, O), h.bf16_bits(np.array([3.0], np.float32))[0], np.uint16)
g[:, 1:Hh + 1, 1:Wh + 1] = h.bf16_bits(dy.transpose(0, 2, 3, 1))
def rows_of(d):
    gg = np.full((B, Hh + 2, wph, O), h.bf16_bits(np.array([3.0], np.float32))[0], np.uint16)
    gg[:, 1:Hh + 1, 1:Wh + 1] = h.bf16_bits(d.transpose(0, 2, 3, 1))
    r = np.zeros((groups_h * 2048 + h.WIN_ROWS + 64, O), np.uint16)
    r[:m_half] = gg.reshape(m_half, O)
    return bo(r)


xbo = rows_of(dy)
x2bo = rows_of(dy2)
pro = h.prologue_object(np.ones(64, np.float32), np.zeros(64, np.float32), 1.0, B, Hh, Wh)
ay = O // 64
out_bytes = groups_h * 2048 * C * 2
outs = []
for ph, (a, b) in enumerate(PHASES):
    # Phase (a, b) = class ph + 1: tap (cy, cx) reads dY at p + (a + cy, b + cx)
    # with the forward kernel tap (K2[a][2 - a - cy], K2[b][2 - b - cx]).
    objs = []
    for ch in range(ay):
        objs.append(pro)
        for cy, cx in TAPS[ph]:
            m = np.zeros((64, h.N), np.float32)
            m[:, :C] = w[ch * 64:(ch + 1) * 64, :, K2[a][2 - a - cy], K2[b][2 - b - cx]]
            objs.append(h.bfp16_encode(h.atb_shuffle(m)))
    two = DS and ph == 0
    if two:  # the shortcut: centre tap = w2^T (a forward conv of dY2)
        for ch in range(ay):
            objs.append(pro)
            m = np.zeros((64, h.N), np.float32)
            m[:, :C] = w2[ch * 64:(ch + 1) * 64, :]
            objs.append(h.bfp16_encode(h.atb_shuffle(m)))
    n = ay * (2 if two else 1)
    cls = ["0"] * 5
    cls[ph + 1] = str(n)
    src = f"_s{ay}x{O}-{ay}x{O}" if two else f"_i{O}"
    ob = bo(np.full(out_bytes // 2, 0x7fc0, np.uint16))
    run(f"g{groups_h}_w{wph}_c{n}{src}_t{'-'.join(cls)}_p{2 << ph}" + ("_n" if narrow else ""),
        {0: [(xbo, 0)] + ([(x2bo, 0)] if two else []), 1: [(bo(np.concatenate(objs)), 0)], 2: [(ob, 0)]})
    outs.append(ob)

m_bytes = B * (H + 2) * wp * C * 2
mb = bo(np.full(m_bytes // 2, 0x7fc0, np.uint16))
run(f"g{B}_w{wp}_c{C // 64}_y{H}", {0: [(o, 0) for o in outs], 2: [(mb, 0)]})
rows = h.bf16_value(get(mb, m_bytes)).reshape(-1, C)
# Row r = padded pixel r + wp + 1: pixel (b, y, x) at b ip + y wp + x.
ip = (H + 2) * wp
idx = (np.arange(B)[:, None, None] * ip + np.arange(H)[None, :, None] * wp + np.arange(W)[None, None, :])
got = rows[idx.reshape(-1)].reshape(B, H, W, C).transpose(0, 3, 1, 2)
check("every real pixel written", not np.isnan(got).any(), f"{int(np.isnan(got).sum())} unwritten")

ref = np.zeros((B, C, H + 2, W + 2))
for ky in range(3):
    for kx in range(3):
        ref[:, :, ky:ky + H:2, kx:kx + W:2] += np.einsum("bohw,oc->bchw", dy, w[:, :, ky, kx], optimize=True)
ref = ref[:, :, 1:H + 1, 1:W + 1]
if DS:
    ref[:, :, ::2, ::2] += np.einsum("bohw,oc->bchw", dy2, w2, optimize=True)
e = float(np.sqrt((np.nan_to_num(got - ref) ** 2).mean() / (ref ** 2).mean()))
check("stride-2 dX (phases + merge" + (" + 1x1 shortcut" if DS else "") + ") vs FP64", e < 0.02, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
