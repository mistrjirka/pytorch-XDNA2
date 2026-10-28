#!/usr/bin/env python3
"""Hardware check of the conv3x3w engines on narrow (64-channel) streams,
where the two halves of a core's output object are two groups of the same 64
channels: --stats (BatchNorm sums of the output) and --epilogue with and
without --epi-dot (activation backward mask + gradient sums).  Each against
numpy on the same bf16 inputs; the conv outputs bit-equal to the plain narrow
stream.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_narrow_hw.py ARTIFACT_DIR
ARTIFACT_DIR holds conv3x3w.xclbin, conv3x3w-stats+coef.xclbin,
conv3x3w-coef+epilogue.xclbin and, for B8 16x16 (groups 2, wp 18):
  g2_w18_c1_i64_n, g2_w18_c1_i64_n_b, g2_w18_c1_i64_n_e64, g2_w18_c1_i64_n_e64_d64,
  g2_w18_c2_i128_n, g2_w18_c2_i128_n_e64_d64 (128-channel input: a 64 -> 128
  conv's dX)
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

art = Path(sys.argv[1])
B, H, W, C, SLOPE = 8, 16, 16, 64, 0.2
wp, m_total, groups = h.geometry(B, H, W)
assert groups == 2
G = f"g{groups}_w{wp}_c1_i64_n"
OBJ = h.PROLOGUE_OBJ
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


def get(b, nbytes, dtype=np.uint16):
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(b.read(nbytes, 0), dtype).copy()


def patched(words, targets, base):
    """Every DDR_PATCH to argument 0 at targets[arg][256 MB region] = (BO, byte offset)."""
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
    ib = bo(k, 1, ins, instr=True)
    k(3, ib, len(ins), base, base, base, base, base).wait(20000)


bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
rnd = lambda *s: bf(rng.standard_normal(s, dtype=np.float32))
rows = groups * h.GROUP_OUT_ROWS + h.WIN_ROWS + wp + 1
margin = (wp + 1) * C * 2
s_bytes = h.GROUP_OUT_ROWS * 128 * 2
valid = np.zeros((B, H + 2, wp), bool)
valid[:, 1:H + 1, 1:W + 1] = True
valid = valid.reshape(-1)


def direct_rows(t):
    r = np.zeros((rows, t.shape[1]), np.uint16)
    g = np.zeros((B, H + 2, wp, t.shape[1]), np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(t.transpose(0, 2, 3, 1))
    r[:m_total] = g.reshape(m_total, t.shape[1])
    return r


def grid_rows(b, n):
    """Padded-grid rows [m_total, 64] from a buffer written at the margin."""
    return h.bf16_value(get(b, n).reshape(-1, C)[:m_total])


def sums(b):
    """Per channel, summed over the 32 cores: (first sum, second sum)."""
    s = get(b, s_bytes).reshape(32, 64, 128)
    tot = np.zeros(256)
    e = np.arange(512)
    for c in range(32):
        vb = s[c].reshape(-1)[((e % 64) // 8) * 128 + (e // 64) * 8 + e % 8]
        tot += vb.astype(np.uint16).view(np.uint32).view(np.float32)
    return tot[:128], tot[128:]


def conv_rows(x, w):
    xp = np.zeros((B, x.shape[1], H + 2, W + 2))
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((B, C, H, W))
    for dy in range(3):
        for dx in range(3):
            out += np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    g = np.zeros((B, H + 2, wp, C))
    g[:, 1:H + 1, 1:W + 1] = out.transpose(0, 2, 3, 1)
    return g.reshape(m_total, C)


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))


failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


x = rnd(B, C, H, W)
w = bf(rng.standard_normal((C, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
wpk = h.pack_weights(w, 1)
kb = kernel("base")
xb = bo(kb, 3, direct_rows(x))
nbytes = rows * C * 2
plain = bo(kb, 5, np.zeros(nbytes // 2, np.uint16))
run(G, "base", {0: [(xb, 0)], 1: [(bo(kb, 4, wpk), 0)], 2: [(plain, margin)]})
z = grid_rows(plain, nbytes)
check("plain narrow conv vs numpy", rel(z[valid], conv_rows(x, w)[valid]) < 0.02,
      f"{100 * rel(z[valid], conv_rows(x, w)[valid]):.2f} %")

# Stats: B = weights + the geometry object.
GEO = h.prologue_object(np.ones(64, np.float32), np.zeros(64, np.float32), 0.0, B, H, W)
ks = kernel("stats+coef")
zs, sb = bo(ks, 5, np.zeros(nbytes // 2, np.uint16)), bo(ks, 5, np.zeros(s_bytes // 2, np.uint16))
xs = bo(ks, 3, direct_rows(x))
run(f"{G}_b", "stats+coef", {0: [(xs, 0)], 1: [(bo(ks, 4, np.concatenate([wpk, GEO])), 0)],
                             2: [(zs, margin)], 4: [(sb, 0)]})
z2 = grid_rows(zs, nbytes)
check("stats stream output == plain", np.array_equal(z2, z))
s1, s2 = sums(sb)
zv = z[valid].astype(np.float64)
e1 = np.abs(s1[:64] - zv.sum(0)).max() / np.abs(zv).sum(0).max()
e2 = np.abs(s2[:64] - (zv * zv).sum(0)).max() / (zv * zv).sum(0).max()
check("stats sums (channels 0-63, both groups)", e1 < 1e-4 and e2 < 1e-4 and not s1[64:].any(),
      f"sum {e1:.1e} square {e2:.1e}")

# Epilogue: g = dX * (bf16(x*scale+shift) > 0 ? 1 : slope), sums of g and
# g*x (or g*x2 with --epi-dot) over the valid pixels.
dz = rnd(B, C, H, W)
sc = (rng.standard_normal(64) * 0.5 + 1).astype(np.float32)
sh = (rng.standard_normal(64) * 0.5).astype(np.float32)
epi = np.zeros(OBJ, np.uint8)  # half 1 left zero: a narrow stream must read half 0 only
epi[:3104] = h.prologue_object(sc, sh, SLOPE, B, H, W)[:3104]
x2 = rnd(B, C, H, W)
# The reference gradient is the plain stream's dX (so only the epilogue differs).
dxb = bo(kb, 5, np.zeros(nbytes // 2, np.uint16))
run(G, "base", {0: [(bo(kb, 3, direct_rows(dz)), 0)], 1: [(bo(kb, 4, wpk), 0)], 2: [(dxb, margin)]})
dxc = grid_rows(dxb, nbytes)
ke = kernel("coef+epilogue")
xg = direct_rows(x)[:m_total].astype(np.uint16)
xv = h.bf16_value(xg).astype(np.float64)
x2v = h.bf16_value(direct_rows(x2)[:m_total]).astype(np.float64)
zz = bf(xv * bf(sc) + sh)  # the core: bf16 scale, fp32 multiply-add, rounded
for cin, dot in ((64, 0), (64, 1), (128, 1)):
    Gk = G if cin == 64 else f"g{groups}_w{wp}_c2_i128_n"
    dzin = dz if cin == 64 else rnd(B, 128, H, W)
    wk = w if cin == 64 else bf(rng.standard_normal((C, 128, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * 128)))
    wpk_k = wpk if cin == 64 else h.pack_weights(wk, 2)
    if cin != 64:
        dxb = bo(kb, 5, np.zeros(nbytes // 2, np.uint16))
        run(Gk, "base", {0: [(bo(kb, 3, direct_rows(dzin)), 0)], 1: [(bo(kb, 4, wpk_k), 0)], 2: [(dxb, margin)]})
        dxc = grid_rows(dxb, nbytes)
    key = f"{Gk}_e64" + ("_d64" if dot else "")
    gb, sb = bo(ke, 5, np.zeros(nbytes // 2, np.uint16)), bo(ke, 5, np.zeros(s_bytes // 2, np.uint16))
    xe = [(bo(ke, 6, direct_rows(x)), 0)] + ([(bo(ke, 6, direct_rows(x2)), 0)] if dot else [])
    run(key, "coef+epilogue", {0: [(bo(ke, 3, direct_rows(dzin)), 0)], 1: [(bo(ke, 4, np.concatenate([wpk_k, epi])), 0)],
                               2: [(gb, margin)], 3: xe, 4: [(sb, 0)]})
    g = grid_rows(gb, nbytes)
    ref = np.where(zz > 0, dxc, bf(bf(np.float32(SLOPE)) * dxc))
    eg = rel(g[valid], ref[valid])
    s1, s2 = sums(sb)
    gv = g[valid].astype(np.float64)
    other = (x2v if dot else xv)[valid]
    e1 = np.abs(s1[:64] - gv.sum(0)).max() / np.abs(gv).sum(0).max()
    e2 = np.abs(s2[:64] - (gv * other).sum(0)).max() / np.abs(gv * other).sum(0).max()
    check(f"epilogue{' + dot' if dot else ''}, {cin}-ch input: g, sums", eg < 1e-3 and e1 < 1e-3 and e2 < 1e-3 and not s1[64:].any(),
          f"g {100 * eg:.2f} %, sum {e1:.1e}, dot {e2:.1e}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
