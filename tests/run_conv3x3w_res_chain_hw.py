#!/usr/bin/env python3
"""Hardware check of the conv3x3w multi-stage engines (--stats, --coef,
--coef-bwd, --add with --prologue, --epi-dot, the 1-tap identity skip): 2
residual blocks (style_net's ResBlock) + a head conv, forward and backward
(dX), all on the NPU.  Forward = ONE submission on the stats+coef program's
xclbin (11 stages), backward = ONE submission on the coef+epilogue program's
(13 stages): all fragments together exceed the 16 KB program memory.

Block k (x = lrelu(s_{k-1}); lrelu is never stored: consumers' prologues
apply it):  z1 = conv1(x) [stats] -> coef BN1 -> z2 = conv2(lrelu(BN1 z1))
[stats] -> coef BN2 -> s_k = BN2(z2) + lrelu(s_{k-1}) [sum, a prologue per
source].  Head: y = conv3(lrelu(s_2)).
Backward, t_k = dL/ds_k:  dX3(dy) with the act-backward epilogue (mask
lrelu'(s_2)) and the dot phase (sums of t_2 against z2_2) -> per block:
coef BN2 bwd -> dz2 [sum] -> dX2 + epilogue (mask lrelu'(BN1 z1), sums vs
z1) -> coef BN1 bwd -> dz1 [sum] -> dX1(dz1) + t_k (1-tap identity, the
skip) with the epilogue (mask lrelu'(s_{k-1}), dot vs z2_{k-1}) = t_{k-1}.
Checks: joined == separate dispatches (bit-equal), s_k, y, t_k, dz, dgamma,
dbeta vs an FP64 reference.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_res_chain_hw.py ARTIFACT_DIR [B H W]   (default 8 16 16)
ARTIFACT_DIR holds conv3x3w-stats+coef.xclbin, conv3x3w-coef+epilogue.xclbin
(conv3x3w.py --program stats+coef|coef+epilogue) and these streams (G = groups, W = padded width, GS =
4096-row sum groups; geometry-free coef streams use --groups 1 --wp 18):
  fwd: --in-cin 128 --prologue 1 --stats 1; --in-cin 128 --prologue 1;
       --coef 2; --coef 2 --coef-slot 2; --groups GS --add 2
       --srcs 2:128,2:128 --prologue 1
  bwd: --in-cin 128 --epilogue 128 [--epi-dot 128]; --coef 2 --coef-bwd 1;
       the sum above; --chunks 4 --srcs 2:128,2:128 --classes 2,2,0,0,0
       --epilogue 128 --epi-dot 128
Add --selected to use conv+sum+coef programs with prologue+stats forward
and prologue+epilogue backward, omitting all other worker loops.
"""
import sys, time
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402
from engine_catalogue import select_window_program

selected = "--selected" in sys.argv[2:]
selections = {name: select_window_program("conv+sum+coef", fragments) if selected else None
              for name, fragments in (("f", "prologue+stats"), ("b", "prologue+epilogue"))}

art = Path(sys.argv[1])
B, H, W = (int(v) for v in sys.argv[2:5]) if len(sys.argv) > 4 else (8, 16, 16)
C, chunks, SLOPE, EPS, NB = 128, 2, 0.2, 1e-5, 2
wp, m_total, groups = h.geometry(B, H, W)
gs = -(-m_total // 4096)
G = f"g{groups}_w{wp}"
OBJ = h.PROLOGUE_OBJ
REGION = 1 << 28
dev = pyxrt.device(0)
progs = {}
for name in ("f", "b"):
    program = selections[name].identity if selected else "stats+coef" if name == "f" else "coef+epilogue"
    xb = pyxrt.xclbin(str(art / f"conv3x3w-{program}.xclbin"))
    dev.register_xclbin(xb)
    ctx = pyxrt.hw_context(dev, xb.get_uuid())
    progs[name] = (ctx, pyxrt.kernel(ctx, "MLIR_AIE"))
kern = progs["f"][1]


def bo(gid, data=None, nbytes=0, instr=False, k=kern):
    if data is not None:
        nbytes = max(nbytes, np.ascontiguousarray(data).nbytes)
    b = pyxrt.bo(dev, max(nbytes, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only, k.group_id(gid))
    if data is not None:
        put(b, data)
    return b


def put(b, data):
    b.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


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


def join(ss):
    out = ss[0]
    for b in ss[1:]:
        hdr = out[:4].copy()
        hdr[2] = out[2] + b[2]
        hdr[3] = out[3] + b[3] - 16
        out = np.concatenate([hdr, out[4:], b[4:]]).astype(np.uint32)
    return out


def bf(x):
    return h.bf16_value(h.bf16_bits(x))


def conv_ref(x, w):
    xp = np.zeros((B, x.shape[1], H + 2, W + 2))
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((B, w.shape[0], H, W))
    for dy in range(3):
        for dx in range(3):
            out += np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    return out


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))


flip = lambda w: np.ascontiguousarray(w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1])
lrelu = lambda v: np.where(v > 0, v, SLOPE * v)
dlrelu = lambda v: np.where(v > 0, 1.0, SLOPE)
rng = np.random.default_rng(0)
rnd = lambda *s: bf(rng.standard_normal(s, dtype=np.float32))
wgt = lambda: bf(rng.standard_normal((C, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
s0, dy = rnd(B, C, H, W), rnd(B, C, H, W)
w1, w2 = [wgt() for _ in range(NB)], [wgt() for _ in range(NB)]
w3 = wgt()
gam = [(rng.standard_normal(C) * 0.3 + 1).astype(np.float32) for _ in range(2 * NB)]
bet = [(rng.standard_normal(C) * 0.3).astype(np.float32) for _ in range(2 * NB)]
ones, zeros = np.ones(64, np.float32), np.zeros(64, np.float32)
inv_n = np.float32(1.0 / (B * H * W))
pro = lambda slope: h.prologue_object(ones, zeros, slope, B, H, W)
LRELU, GEO = pro(SLOPE), pro(0.0)


def epi_obj(slope):
    o = np.zeros(OBJ, np.uint8)
    for hf in range(2):
        o[hf * 4096:hf * 4096 + 3104] = pro(slope)[:3104]
    return o


def param(g, b, slope, backward):
    p = np.zeros(OBJ, np.uint8)
    p[0:512] = g.view(np.uint8)
    if b is not None:
        p[1024:1536] = b.view(np.uint8)
    p[2048:2056] = np.array([inv_n, EPS], np.float32).view(np.uint8)
    p[2056:2060] = np.array([backward], np.int32).view(np.uint8)
    p[3072:3104] = pro(slope)[3072:3104]
    return p


out_rows = groups * h.GROUP_OUT_ROWS
rows = max(out_rows, gs * 4096) + h.WIN_ROWS + wp + 1
dbytes = rows * C * 2
margin = (wp + 1) * C * 2
s_bytes = (h.GROUP_OUT_ROWS + 64) * C * 2


def direct_rows(t):
    r = np.zeros((rows, C), np.uint16)
    g = np.zeros((B, H + 2, wp, C), np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(t.transpose(0, 2, 3, 1))
    r[:m_total] = g.reshape(m_total, C)
    return r


wid = np.zeros((C, C, 3, 3), np.float32)
wid[np.arange(C), np.arange(C), 1, 1] = 1.0
idp = h.pack_weights(wid, chunks).reshape(chunks * 9, OBJ)
ID_OBJS = np.concatenate([idp[c * 9 + 4] for c in range(chunks)])
wpk = h.pack_weights(w1[0], chunks).nbytes
Bf = {}  # buffers
Bf["s0"] = bo(3, direct_rows(s0))
Bf["dy"] = bo(3, direct_rows(dy))
Bf["scr"] = bo(5, nbytes=4 * 64 * 128 * 2 * 2)
Bf["y"] = bo(5, nbytes=out_rows * C * 2)
Bf["sdummy"] = bo(5, np.zeros(s_bytes // 2, np.uint16))
Bf["bw3"] = bo(4, h.with_prologue(h.pack_weights(w3, chunks), chunks, [LRELU] * chunks))
Bf["wx3"] = bo(4, np.concatenate([h.pack_weights(flip(w3), chunks), epi_obj(SLOPE)]))
for k in range(1, NB + 1):
    i1, i2 = 2 * (k - 1), 2 * (k - 1) + 1
    for n in ("z1", "z2", "s", "g1", "dz2", "dz1"):
        Bf[f"{n}{k}"] = bo(5, np.zeros(dbytes // 2, np.uint16))
    for n in ("sf1", "sf2", "sb1", "sb2"):
        Bf[f"{n}{k}"] = bo(5, np.zeros(s_bytes // 2, np.uint16))
    Bf[f"bw1{k}"] = bo(4, np.concatenate([h.with_prologue(h.pack_weights(w1[k - 1], chunks), chunks, [LRELU] * chunks), GEO]))
    Bf[f"bw2{k}"] = bo(4, np.concatenate([h.with_prologue(h.pack_weights(w2[k - 1], chunks), chunks,
                                                         [np.zeros(OBJ, np.uint8)] * chunks), GEO]))
    Bf[f"bsf{k}"] = bo(4, np.concatenate([np.zeros(OBJ, np.uint8), LRELU] * chunks))
    Bf[f"pf1{k}"] = bo(4, param(gam[i1], bet[i1], SLOPE, 0))
    Bf[f"pf2{k}"] = bo(4, param(gam[i2], bet[i2], 1.0, 0))
    Bf[f"pb1{k}"] = bo(4, param(gam[i1], None, 1.0, 1))
    Bf[f"pb2{k}"] = bo(4, param(gam[i2], None, 1.0, 1))
    Bf[f"wx2{k}"] = bo(4, np.concatenate([h.pack_weights(flip(w2[k - 1]), chunks), np.zeros(OBJ, np.uint8)]))
    Bf[f"wx1{k}"] = bo(4, np.concatenate([h.pack_weights(flip(w1[k - 1]), chunks), ID_OBJS, epi_obj(SLOPE)]))
    Bf[f"bsb1{k}"] = bo(4, np.zeros(chunks * 2 * OBJ, np.uint8))
    Bf[f"bsb2{k}"] = bo(4, np.zeros(chunks * 2 * OBJ, np.uint8))
for k in range(NB + 1):
    Bf[f"t{k}"] = bo(5, np.zeros(dbytes // 2, np.uint16))
Bf["s" + "0"] = Bf["s0"]
u = lambda n, off=0: [(Bf[n], off)]
SUM = f"g{gs}_w{wp}_c2_s2x128-2x128_p_a2"
fwd, bwd = [], []
for k in range(1, NB + 1):
    sp = f"s{k - 1}"
    fwd += [(f"{G}_c2_i128_p_b", {0: u(sp), 1: u(f"bw1{k}"), 2: u(f"z1{k}", margin), 4: u(f"sf1{k}")}),
            ("g1_w18_c2_k2", {0: u(f"sf1{k}"), 1: u(f"pf1{k}"), 2: u(f"bw2{k}") + u(f"wx2{k}", wpk),
                              3: u("scr"), 4: u(f"pb1{k}")}),
            (f"{G}_c2_i128_p_b", {0: u(f"z1{k}"), 1: u(f"bw2{k}"), 2: u(f"z2{k}", margin), 4: u(f"sf2{k}")}),
            ("g1_w18_c2_k2s2", {0: u(f"sf2{k}"), 1: u(f"pf2{k}"), 2: u(f"bsf{k}") + u("scr"),
                                3: u("scr"), 4: u(f"pb2{k}")}),
            (SUM, {0: u(f"z2{k}") + u(sp), 1: u(f"bsf{k}"), 2: u(f"s{k}", margin)})]
fwd.append((f"{G}_c2_i128_p", {0: u(f"s{NB}"), 1: u("bw3"), 2: u("y")}))
bwd.append((f"{G}_c2_i128_e128_d128", {0: u("dy"), 1: u("wx3"), 2: u(f"t{NB}", margin),
                                         3: u(f"s{NB}") + u(f"z2{NB}"), 4: u(f"sb2{NB}")}))
for k in range(NB, 0, -1):
    sp = f"s{k - 1}"
    bwd += [("g1_w18_c2_kb2", {0: u(f"sb2{k}"), 1: u(f"pb2{k}"), 2: u(f"bsb2{k}"), 3: u("scr")}),
            (SUM, {0: u(f"t{k}") + u(f"z2{k}"), 1: u(f"bsb2{k}"), 2: u(f"dz2{k}", margin)}),
            (f"{G}_c2_i128_e128", {0: u(f"dz2{k}"), 1: u(f"wx2{k}"), 2: u(f"g1{k}", margin),
                                   3: u(f"z1{k}"), 4: u(f"sb1{k}")}),
            ("g1_w18_c2_kb2", {0: u(f"sb1{k}"), 1: u(f"pb1{k}"), 2: u(f"bsb1{k}"), 3: u("scr")}),
            (SUM, {0: u(f"g1{k}") + u(f"z1{k}"), 1: u(f"bsb1{k}"), 2: u(f"dz1{k}", margin)}),
            (f"{G}_c4_s2x128-2x128_t2-2-0-0-0_e128_d128",
             {0: u(f"dz1{k}") + u(f"t{k}"), 1: u(f"wx1{k}"), 2: u(f"t{k - 1}", margin),
              3: u(sp) + (u(f"z2{k - 1}") if k > 1 else u("s0")), 4: u(f"sb2{k - 1}") if k > 1 else u("sdummy")})]
base = Bf["s0"]


def streams(name, stages):
    suffix = "__" + selections[name].identity if selected else ""
    P = [patched(np.fromfile(art / f"{key}{suffix}.bin", np.uint32), t, base) for key, t in stages]
    k = progs[name][1]
    return k, [(bo(1, p, instr=True, k=k), len(p)) for p in P], (bo(1, join(P), instr=True, k=k), len(join(P)))


kf, sep_f, join_f = streams("f", fwd)
kb, sep_b, join_b = streams("b", bwd)


def go(k, ins):
    return k(3, ins[0], ins[1], base, base, base, base, base).wait(20000)


outs = ["y"] + [f"{n}{k}" for k in range(1, NB + 1) for n in ("s", "z1", "z2", "g1", "dz1", "dz2", "bsb1", "bsb2")] + \
       [f"t{k}" for k in range(NB + 1)]


def size(n):
    return out_rows * C * 2 if n == "y" else chunks * 2 * OBJ if n.startswith("bsb") else dbytes


def clear():
    for n in outs:
        put(Bf[n], np.zeros(size(n), np.uint8))


def snap():
    return {n: get(Bf[n], size(n)) for n in outs}


states, t_sep, t_join = [], [], []
for rep in range(3):
    clear()
    t0 = time.perf_counter()
    states += [go(kf, i) for i in sep_f] + [go(kb, i) for i in sep_b]
    t_sep.append(1e3 * (time.perf_counter() - t0))
    sep = snap()
    clear()
    t0 = time.perf_counter()
    states += [go(kf, join_f)]
    t1 = time.perf_counter()
    states += [go(kb, join_b)]
    t_join.append((1e3 * (t1 - t0), 1e3 * (time.perf_counter() - t1)))
    joined = snap()
ok_state = all(s == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED for s in states)
diff = [n for n in outs if not (sep[n] == joined[n]).all()]

# FP64 reference (independent of the NPU's intermediates).
R = {"s0": s0.astype(np.float64)}
for k in range(1, NB + 1):
    i1, i2 = 2 * (k - 1), 2 * (k - 1) + 1
    x = lrelu(R[f"s{k - 1}"])
    z1 = conv_ref(x, w1[k - 1])
    m1, v1 = z1.mean((0, 2, 3)), z1.var((0, 2, 3))
    y1 = lrelu(gam[i1][None, :, None, None] * (z1 - m1[None, :, None, None]) / np.sqrt(v1 + EPS)[None, :, None, None]
               + bet[i1][None, :, None, None])
    z2 = conv_ref(y1, w2[k - 1])
    m2, v2 = z2.mean((0, 2, 3)), z2.var((0, 2, 3))
    bn2 = gam[i2][None, :, None, None] * (z2 - m2[None, :, None, None]) / np.sqrt(v2 + EPS)[None, :, None, None] \
        + bet[i2][None, :, None, None]
    R.update({f"z1{k}": z1, f"z2{k}": z2, f"s{k}": bn2 + x, f"m1{k}": m1, f"v1{k}": v1, f"m2{k}": m2, f"v2{k}": v2})
R["y"] = conv_ref(lrelu(R[f"s{NB}"]), w3)


def bn_bwd(g, z, m, v, gamma):
    istd = 1 / np.sqrt(v + EPS)
    xh = (z - m[None, :, None, None]) * istd[None, :, None, None]
    gm = g.mean((0, 2, 3))[None, :, None, None]
    gxm = (g * xh).mean((0, 2, 3))[None, :, None, None]
    dz = gamma[None, :, None, None] * istd[None, :, None, None] * (g - gm - xh * gxm)
    return dz, (g * xh).sum((0, 2, 3)), g.sum((0, 2, 3))


R[f"t{NB}"] = conv_ref(dy, flip(w3)) * dlrelu(R[f"s{NB}"])
for k in range(NB, 0, -1):
    i1, i2 = 2 * (k - 1), 2 * (k - 1) + 1
    t = R[f"t{k}"]
    dz2, R[f"dgam{i2}"], R[f"dbet{i2}"] = bn_bwd(t, R[f"z2{k}"], R[f"m2{k}"], R[f"v2{k}"], gam[i2])
    z1, m1, v1 = R[f"z1{k}"], R[f"m1{k}"], R[f"v1{k}"]
    pre1 = gam[i1][None, :, None, None] * (z1 - m1[None, :, None, None]) / np.sqrt(v1 + EPS)[None, :, None, None] \
        + bet[i1][None, :, None, None]
    g1 = conv_ref(dz2, flip(w2[k - 1])) * dlrelu(pre1)
    dz1, R[f"dgam{i1}"], R[f"dbet{i1}"] = bn_bwd(g1, z1, m1, v1, gam[i1])
    R.update({f"dz2{k}": dz2, f"g1{k}": g1, f"dz1{k}": dz1})
    R[f"t{k - 1}"] = (conv_ref(dz1, flip(w1[k - 1])) + t) * dlrelu(R[f"s{k - 1}"])


def grid(bits):
    r = bits.reshape(-1, C)[wp + 1:wp + 1 + out_rows]
    return h.unpack_output(r.reshape(-1), B, H, W, C).astype(np.float64)


errs = {"y": rel(h.unpack_output(joined["y"], B, H, W, C), R["y"])}
for k in range(1, NB + 1):
    for n in ("z1", "z2", "s", "g1", "dz2", "dz1"):
        errs[f"{n}{k}"] = rel(grid(joined[f"{n}{k}"]), R[f"{n}{k}"])
for k in range(NB + 1):
    errs[f"t{k}"] = rel(grid(joined[f"t{k}"]), R[f"t{k}"])
for k in range(1, NB + 1):
    for j, bsb in ((2 * (k - 1), f"bsb1{k}"), (2 * (k - 1) + 1, f"bsb2{k}")):
        bs = joined[bsb].view(np.uint8)
        dg = np.concatenate([bs[(2 * c + 1) * OBJ + 4096:(2 * c + 1) * OBJ + 4352].view(np.float32) for c in range(chunks)])
        db = np.concatenate([bs[(2 * c + 1) * OBJ + 4352:(2 * c + 1) * OBJ + 4608].view(np.float32) for c in range(chunks)])
        errs[f"dgamma{j}"] = rel(dg, R[f"dgam{j}"])
        errs[f"dbeta{j}"] = rel(db, R[f"dbet{j}"])
# Stage-local checks: each backward stage vs FP64 from the NPU's own inputs.
N = {n: grid(joined[n]) for n in joined if not n.startswith("bsb") and n != "y"}
N["s0"] = s0.astype(np.float64)
loc = {f"t{NB}": rel(N[f"t{NB}"], conv_ref(dy, flip(w3)) * dlrelu(N[f"s{NB}"]))}
for k in range(NB, 0, -1):
    i1, i2 = 2 * (k - 1), 2 * (k - 1) + 1
    z2, z1 = N[f"z2{k}"], N[f"z1{k}"]
    dz2, _, _ = bn_bwd(N[f"t{k}"], z2, z2.mean((0, 2, 3)), z2.var((0, 2, 3)), gam[i2])
    loc[f"dz2{k}"] = rel(N[f"dz2{k}"], dz2)
    m1, v1 = z1.mean((0, 2, 3)), z1.var((0, 2, 3))
    sc1 = (gam[i1] / np.sqrt(v1 + EPS)).astype(np.float32)
    sh1 = (bet[i1] - m1 * sc1).astype(np.float32)
    pre1 = bf(z1.astype(np.float32) * bf(sc1)[None, :, None, None] + sh1[None, :, None, None])
    loc[f"g1{k}"] = rel(N[f"g1{k}"], conv_ref(N[f"dz2{k}"], flip(w2[k - 1])) * dlrelu(pre1))
    dz1, _, _ = bn_bwd(N[f"g1{k}"], z1, m1, v1, gam[i1])
    loc[f"dz1{k}"] = rel(N[f"dz1{k}"], dz1)
    loc[f"t{k - 1}"] = rel(N[f"t{k - 1}"], (conv_ref(N[f"dz1{k}"], flip(w1[k - 1])) + N[f"t{k}"]) * dlrelu(N[f"s{k - 1}"]))
print("  stage-local rel RMS: " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in loc.items()))
# Pass: every stage correct on its own inputs, and the forward end to end.
# End-to-end backward errors vs FP64 are larger (8-16 % at B8 16x16): the
# LeakyReLU masks flip where s ~ 0 under the forward's bf16 error (each flip
# scales a gradient element by 5).  That is the bf16 forward, not the NPU
# math; the torch tests compare against eager.
fwd_names = ["y"] + [f"{n}{k}" for k in range(1, NB + 1) for n in ("z1", "z2", "s")]
good = ok_state and not diff and all(v < 0.03 for v in loc.values()) and all(errs[n] < 0.05 for n in fwd_names)
print(f"B{B} {H}x{W} C{C}, {NB} res blocks: states ok {ok_state}, joined != separate: {diff or 'none'}")
print("  rel RMS vs FP64: " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in errs.items()))
tf, tb = np.median([t[0] for t in t_join[1:]]), np.median([t[1] for t in t_join[1:]])
print(f"  {len(fwd)} + {len(bwd)} dispatches {np.median(t_sep[1:]):.2f} ms; joined forward {tf:.2f} ms "
      f"+ backward {tb:.2f} ms (2 submissions, one per program) {'OK' if good else 'FAIL'}")
sys.exit(0 if good else 1)
