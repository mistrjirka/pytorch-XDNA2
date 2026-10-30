#!/usr/bin/env python3
"""Hardware check of conv3x3w --pool (2x2 stride-2 max pool on the NPU) and of
the backward's select (an identity conv whose epilogue keeps dY where the
pool's index equals phase p: the epilogue's eq mode).
Forward: full-grid rows of a C-channel tensor -> max over each 2x2 window of
act(x * scale + shift) at channels 0..C, the first max's index (torch's scan
order) at C..2C, standard half-grid rows of 2C channels, pads 0; against
numpy bit for bit, on inputs with many ties (ReLU zeros, few levels).
Backward: per phase p, dY * (index == p): exactly 0 off the mask, dY within
the identity conv's bfp16 rounding of its input on it.

Runs with the system Python (pyxrt). Add --selected to build the pool
and convolution consumers from independent selected-engine programs.
usage: run_conv3x3w_pool_hw.py ARTIFACT_DIR
ARTIFACT_DIR holds conv3x3w-phase+pool.xclbin, conv3x3w.xclbin and the
streams g8_w18_c1_i64_v16, g8_w18_c2_i128_v16 (--groups 8 --wp 18 --chunks
C/64 --in-cin C --pool 16 --program phase+pool) and g2_w10_c1_i64_t0-1-0-0-0_n_e128
(--groups 2 --wp 10 --chunks 1 --in-cin 64 --classes 0,1,0,0,0 --narrow 1
--epilogue 128).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402
from engine_catalogue import select_window_program

selected = "--selected" in sys.argv[2:]
selections = {"phase+pool": select_window_program("pool", "none"),
              "base": select_window_program("conv", "epilogue")}

art = Path(sys.argv[1])
B, H, W = 8, 16, 16
wp, m_total, _ = h.geometry(B, H, W)
Hh, Wh = H // 2, W // 2
wph, m_half, _ = h.geometry(B, Hh, Wh)
per = (Hh + 2) * wph
units = -(-(-(-B * per // 64)) // 32) * 32  # conv3x3w.pool_plan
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


def pool_ref(z):
    """Max and first max's index (dy, dx order, strict >) per 2x2 window."""
    cand = [z[:, :, a::2, b::2] for a in range(2) for b in range(2)]
    mx, idx = cand[0].copy(), np.zeros(cand[0].shape, np.float32)
    for p in range(1, 4):
        gt = cand[p] > mx
        mx = np.where(gt, cand[p], mx)
        idx = np.where(gt, np.float32(p), idx)
    return mx, idx


def half_rows(t):
    g = np.zeros((B, Hh + 2, wph, t.shape[1]), np.uint16)
    g[:, 1:Hh + 1, 1:Wh + 1] = h.bf16_bits(t.transpose(0, 2, 3, 1))
    return g.reshape(m_half, t.shape[1])


kp = kernel("phase+pool")
for C, slope in ((64, 0.0), (128, 0.2)):
    # Few levels: many ties, before and after the activation.
    x = bf(np.round(rng.standard_normal((B, C, H, W)) * 2).astype(np.float32) / 2)
    sc = bf((rng.standard_normal(C) * 0.5 + 1).astype(np.float32))
    sc[::7] *= -1  # negative scales: max after the affine, not before
    sh = np.round(rng.standard_normal(C) * 2).astype(np.float32) / 4
    rows = np.zeros((m_total + 4096, C), np.uint16)
    g = np.zeros((B, H + 2, wp, C), np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    g[:, 0], g[:, :, 0] = 0x7fc0, 0x7fc0  # NaN in pads: no real position may read them
    rows[:m_total] = g.reshape(m_total, C)
    pro = np.concatenate([h.prologue_object(sc[c * 64:(c + 1) * 64], sh[c * 64:(c + 1) * 64], slope, B, H, W)
                          for c in range(C // 64)])
    out_rows = units * 64
    ob = bo(kp, 5, np.full(out_rows * 2 * C, 0x7fc0, np.uint16))
    run(f"g{B}_w{wp}_c{C // 64}_i{C}_v{H}", "phase+pool", {0: [(bo(kp, 3, rows), 0)], 1: [(bo(kp, 4, pro), 0)],
                                                          2: [(ob, 0)]})
    got = get(ob, out_rows * 2 * C * 2).reshape(out_rows, 2 * C)[:m_half]
    z = bf(x * sc[None, :, None, None] + sh[None, :, None, None])
    z = np.maximum(z, bf(z * bf(np.float32(slope))))
    mx, idx = pool_ref(z)
    ref = np.concatenate([half_rows(mx), half_rows(idx)], axis=1)
    # The max may differ in the sign of zero (ties of -0 and +0 at ReLU
    # zeros; equal values), the index bit for bit.
    gv, rv = h.bf16_value(got), h.bf16_value(ref)
    diff = int((gv[:, :C] != rv[:, :C]).sum() + (got[:, C:] != ref[:, C:]).sum())
    ties = float((z[:, :, 0::2, 0::2] == z[:, :, 0::2, 1::2]).mean())
    check(f"pool C{C} == numpy (max, index, pads 0)", diff == 0, f"{diff} of {ref.size} differ, {100 * ties:.0f} % ties")

# Backward select for phase p: identity conv of dY with the eq epilogue on
# the index rows (C = 64, the index at channel 64 of the 128-channel rows).
C = 64
kb = kernel("base")
dy = bf(rng.standard_normal((B, C, Hh, Wh), dtype=np.float32))
gh = 2
rows_h = gh * h.GROUP_OUT_ROWS + h.WIN_ROWS + wph + 1
din = np.zeros((rows_h, C), np.uint16)
din[:m_half] = half_rows(dy)
# The index rows of [max | index]: the C = 128 case's first 64 channels.
xrows = np.zeros((rows_h, 2 * C), np.uint16)
xrows[:m_half, C:] = ref[:, 128:128 + C]
idx_c = h.bf16_value(ref[:, 128:128 + C])
wid = np.zeros((C, C, 3, 3), np.float32)
wid[np.arange(C), np.arange(C), 1, 1] = 1
OBJ = h.PROLOGUE_OBJ
wcen = h.pack_weights(wid, 1)[4 * OBJ:5 * OBJ]
margin = (wph + 1) * C * 2
nbytes = gh * h.GROUP_OUT_ROWS * C * 2 + margin
dyv = h.bf16_value(din[:m_half]).astype(np.float32)
valid = np.zeros((B, Hh + 2, wph), bool)
valid[:, 1:Hh + 1, 1:Wh + 1] = True
valid = valid.reshape(-1)
for p in range(4):
    epi = np.zeros(OBJ, np.uint8)
    o = h.prologue_object(np.ones(C, np.float32), np.full(C, -p, np.float32), 0.0, B, Hh, Wh)
    hdr = o[3072:3104].view(np.uint32).copy()
    hdr[6] = 1  # eq mode
    o[3072:3104] = hdr.view(np.uint8)
    epi[:3104] = o[:3104]
    gb = bo(kb, 5, np.zeros(nbytes // 2, np.uint16))
    sb = bo(kb, 5, np.zeros(h.GROUP_OUT_ROWS * 128, np.uint16))
    run(f"g{gh}_w{wph}_c1_i64_t0-1-0-0-0_n_e128", "base",
        {0: [(bo(kb, 3, din), 0)], 1: [(bo(kb, 4, np.concatenate([wcen, epi])), 0)], 2: [(gb, margin)],
         3: [(bo(kb, 6, xrows), C * 2)], 4: [(sb, 0)]})
    gg = h.bf16_value(get(gb, nbytes).reshape(-1, C)[:m_half])
    m = (idx_c == p)[valid]
    gv_, dv_ = gg[valid], dyv[valid]
    off = int((gv_[~m] != 0).sum())
    e = float(np.sqrt(((gv_[m] - dv_[m]) ** 2).mean() / (dv_[m] ** 2).mean()))
    check(f"select phase {p}: dY * (index == p)", off == 0 and e < 0.01, f"{off} nonzero off the mask, {100 * e:.2f} % on it")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
