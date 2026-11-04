#!/usr/bin/env python3
"""Hardware check of the Adam engine (xdna_train/_designs/adam.py): a
parameter's state in chunks [G fp32 | P | M | V bf16], 3 steps (Adam, then
AdamW), each against torch's fused Adam math in float32 from the NPU's own
previous state (so only one step's rounding is compared): every P, M, V
within 1 bf16 ulp, most bit-exact; without weight decay a zero gradient
keeps zero moments zero (sqrt(0) must not give NaN).

Runs with the system Python (pyxrt).
Then the pack stage: a 3x3 weight's state in its chunk
order, one step, and every forward and dX weight object in F and D
byte-equal to the host packer's (conv_pack.cpp, ported below) of the NPU's
updated weights, prologue slots and the block's extra object untouched.

usage: run_adam_hw.py ARTIFACT_DIR [CHUNKS CIN COUT [D_SLOT [F_S2 D_S2]]] [--combined] [--dump DIR]
(holds adam.xclbin and the stream: adam.py --chunks CHUNKS --cin CIN --cout
COUT --f-obs F --d-obs D [--d-slot 9] with F = 10 CIN / 64 + 1, D = D_SLOT
COUT / 64 + 1; default 608 256 256, D_SLOT 10.  F_S2 / D_S2 > 0: the
stride-2 layouts (--f-s2 / --d-s2), F / D their objects used + 1)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyxrt

# --combined: the streams of weight_update.py (dW, Adam and packs in one image).
COMBINED = "--combined" in sys.argv
sys.argv = [a for a in sys.argv if a != "--combined"]
# --dump DIR: save each step's NPU P/M/V bits, to compare two kernels value for value.
DUMP = None
if "--dump" in sys.argv:
    at = sys.argv.index("--dump")
    DUMP = Path(sys.argv[at + 1])
    del sys.argv[at:at + 2]
    DUMP.mkdir(parents=True, exist_ok=True)
art = Path(sys.argv[1])
CHUNKS, CIN, COUT = (int(v) for v in sys.argv[2:5]) if len(sys.argv) > 4 else (608, 256, 256)
CHUNK = 1024
N = CHUNKS * CHUNK
OBJ, SLOT, ROWS, OUT_OBJ, IN_OBJ = 9216, 10, 4, 3 * 1024, 5 * 1024
D_SLOT = int(sys.argv[5]) if len(sys.argv) > 5 else SLOT  # 9: dX taps back to back, no prologue slots
F_S2, D_S2 = (int(v) for v in sys.argv[6:8]) if len(sys.argv) > 7 else (0, 0)
# adam.py S2_TAPS / S2_KERNEL / s2_fwd_slots / s2_dx_slots (IRON-free copies).
S2_TAPS = [[(1, 1)], [(1, 0), (1, 1)], [(0, 1), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 1)]]
S2_KERNEL = [[-1, 1], [0, 2]]


def s2_slots(n, fwd, mode):
    pro = (mode >> 1) & 1 if fwd else 1
    nb, extra = ((mode >> 2) & 1, 0) if fwd else (0, mode - 1)
    at, base = {}, 0
    for ph, taps in enumerate(S2_TAPS):
        a, b = divmod(ph, 2)
        for ch in range(n):
            for j, (y, x) in enumerate(taps):
                t = 3 * S2_KERNEL[a][y] + S2_KERNEL[b][x] if fwd else 3 * S2_KERNEL[a][2 - a - y] + S2_KERNEL[b][2 - b - x]
                at[ch, t] = base + ch * (pro + len(taps)) + pro + j
        base += (n + (nb if ph == 0 else 0)) * (pro + len(taps)) + (extra if ph == 0 else 0)
    return at, base


F_AT = s2_slots(CIN // 64, True, F_S2) if F_S2 else None
D_AT = s2_slots(COUT // 64, False, D_S2) if D_S2 else None
F_OBS = F_AT[1] + 1 if F_S2 else SLOT * CIN // 64 + 1
D_OBS = D_AT[1] + 1 if D_S2 else D_SLOT * COUT // 64 + 1
KEY = (f"n{CHUNKS}_i{CIN}_o{COUT}_f{F_OBS}_d{D_OBS}" + ("" if D_SLOT == SLOT else f"_s{D_SLOT}")
       + (f"_fs{F_S2}" if F_S2 else "") + (f"_ds{D_S2}" if D_S2 else ""))
# adam.py's buffer sizes: P = the scalars' copies + staging (per column the
# largest kind's steps x 4 rows: adam.pack_steps, the cheaper scheme).
def cdiv(a, b):
    return -(-a // b)


def steps(pairs, s2):
    taps = 2 * cdiv(3 * pairs, 8)
    return taps if s2 else min(18 * cdiv(cdiv(pairs, 4), 8), taps)


PER_COL = max(steps((COUT // 128) * (CIN // 64), F_S2), steps((CIN // 128) * (COUT // 64), D_S2))
P_ELEMS = ROWS * IN_OBJ + 8 * PER_COL * ROWS * OUT_OBJ
F_BYTES, D_BYTES = COUT // 128 * F_OBS * OBJ, CIN // 128 * D_OBS * OBJ
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / ("weight_update.xclbin" if COMBINED else "adam.xclbin")))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
k = pyxrt.kernel(ctx, "MLIR_AIE")


def bf16(x):
    """float32 -> bf16 bits, nearest even (NaN quiet)."""
    u = np.asarray(x, np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where((u & 0x7FFFFFFF) > 0x7F800000, np.uint16(0x7FC0), r)


def f32(b):
    return (np.asarray(b, np.uint32) << 16).view(np.float32)


def bo(nbytes, gid, data=None, instr=False):
    b = pyxrt.bo(dev, max(nbytes, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only, k.group_id(gid))
    if data is not None:
        b.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return b


def state(g, p, m, v):
    s = np.zeros((CHUNKS, IN_OBJ), np.uint16)
    s[:, :2 * CHUNK] = g.astype(np.float32).reshape(CHUNKS, CHUNK).view(np.uint16)
    for i, a in enumerate((p, m, v)):
        s[:, (2 + i) * CHUNK:(3 + i) * CHUNK] = a.reshape(CHUNKS, CHUNK)
    return s


def reference(g, p, m, v, lr, b1, b2, eps, wd, step, adamw):
    """torch's fused Adam (aten FusedAdamKernel): float32 math, bf16 state."""
    g, p, m, v = f32(bf16(g)), f32(p), f32(m), f32(v)
    if adamw:
        p = p * np.float32(1 - lr * wd)
    elif wd:
        g = g + np.float32(wd) * p
    m = m + np.float32(1 - b1) * (g - m)
    v = v * np.float32(b2) + np.float32(1 - b2) * g * g
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    denom = np.sqrt(v) / np.float32(np.sqrt(bc2)) + np.float32(eps)
    p = p - np.float32(lr / bc1) * m / denom
    return bf16(p), bf16(m), bf16(v)


def pack_objects(w, cout, cin):
    """conv_pack.cpp xdna_conv3x3w_pack_weights_plan_bfp16 for every (output
    block, input chunk, tap): w [cout][cin][9] bf16 bits -> [ob][ch][t][9216] bytes."""
    nob, nch = cout // 128, cin // 64
    # [ob][n16 8][two 2][nl 8] x [ch][k8 8][kl 8] x [t]
    v = w.reshape(nob, 8, 2, 8, nch, 8, 8, 9).transpose(0, 4, 7, 1, 5, 2, 3, 6)  # ob ch t n16 k8 two nl kl
    e = ((v >> 7) & 0xFF).astype(np.int64)
    mx = e.max(axis=-1)
    f = f32(v).astype(np.float64) * np.exp2(133.0 - mx)[..., None]
    q = np.clip(np.rint(f), -128, 127).astype(np.int8).view(np.uint8)
    out = np.concatenate([mx.astype(np.uint8)[..., None], q], axis=-1)  # [.., 9]
    return out.reshape(nob, nch, 9, OBJ)


ins = np.fromfile(art / f"{'adam_' if COMBINED else ''}{KEY}.bin", dtype=np.uint32)
ibo = bo(ins.nbytes, 1, ins, instr=True)
rng = np.random.default_rng(0)
p = bf16(rng.standard_normal(N) * 0.05)
m = bf16(rng.standard_normal(N) * 1e-3)
v = bf16(np.abs(rng.standard_normal(N)) * 1e-6)
v[::97] = 0  # a parameter whose gradient was always zero
m[::97] = 0
failures = []
lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
for step, (wd, adamw) in enumerate(((0.0, False), (0.01, False), (0.01, True)), start=1):
    g = (rng.standard_normal(N) * 1e-2).astype(np.float32)
    g[::97] = 0
    s = state(g, p, m, v)
    # S and O one buffer (in place, as the backend runs it: the pack stage
    # reads the updated P from S).
    sbo = obo = bo(s.nbytes, 3, s)
    prm = np.array([-lr / (1 - b1 ** step), 1 / np.sqrt(1 - b2 ** step), eps, 1 - b1, b2, 1 - b2,
                    0.0 if adamw else wd, 1 - lr * wd if adamw else 1.0], np.float32)
    pv = np.zeros(P_ELEMS, np.uint16)
    for r in range(ROWS):
        pv[r * IN_OBJ:r * IN_OBJ + 16] = prm.view(np.uint16)
    pbo = bo(pv.nbytes, 4, pv)
    fbo = bo(F_BYTES, 6, np.full(F_BYTES, 0xA5, np.uint8))
    dbo = bo(D_BYTES, 7, np.full(D_BYTES, 0xA5, np.uint8))
    t0 = time.perf_counter()
    state_ = k(3, ibo, len(ins), sbo, pbo, obo, fbo, dbo).wait(20000)
    if state_ != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        print(f"step {step}: run {state_}")
        failures.append(f"{step} run")
    ms = 1e3 * (time.perf_counter() - t0)
    obo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    o = np.frombuffer(obo.read(s.nbytes, 0), np.uint16).reshape(CHUNKS, 5 * CHUNK)
    got = [o[:, (2 + i) * CHUNK:(3 + i) * CHUNK].reshape(N) for i in range(3)]
    ref = reference(g, p, m, v, lr, b1, b2, eps, wd, step, adamw)
    if DUMP is not None:
        np.savez(DUMP / f"step{step}.npz", p=got[0], m=got[1], v=got[2])
    for name, a, b in zip("PMV", got, ref):
        ulp = np.abs(a.astype(np.int32) - b.astype(np.int32))  # same sign: bits differ by ulps
        exact = float(np.mean(ulp == 0))
        ok = ulp.max() <= 1 and exact > 0.99 and np.array_equal(np.sign(f32(a)), np.sign(f32(b)))
        print(f"step {step} {'AdamW' if adamw else 'Adam'} wd {wd} {name}: {'OK' if ok else 'FAIL'} "
              f"max {ulp.max()} ulp, {100 * exact:.3f}% exact  ({ms:.2f} ms dispatch, {N} values)")
        if not ok:
            failures.append(f"{step}{name}")
    if step == 1 and not (np.all(got[2][::97] == 0) and np.all(got[1][::97] == 0)):
        failures.append(f"{step} zero moments")
        print(f"step {step}: zero moments FAIL")
    p, m, v = got
    nob, nch = COUT // 128, CIN // 64
    real = nob * nch * 72 * CHUNK
    # state chunk ((ob nch + ch) 9 + t) 8 + 2 rowc + half, inside [cib][cob][a][e]
    w = got[0][:real].reshape(nob, nch, 9, 4, 2, 4, 4, 8, 8)  # ob ch t rowc half cib cob a e
    w = w.transpose(0, 3, 6, 8, 1, 4, 5, 7, 2).reshape(COUT, CIN, 9)  # co = (ob rowc cob e), ci = (ch half cib a)
    for name, wt, bo_, nbytes, obs, slot, at in (
            ("forward", w, fbo, F_BYTES, F_OBS, SLOT, F_AT),
            ("dX", w.transpose(1, 0, 2)[:, :, ::-1].copy(), dbo, D_BYTES, D_OBS, D_SLOT, D_AT)):
        bo_.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        got_b = np.frombuffer(bo_.read(nbytes, 0), np.uint8).reshape(-1, obs, OBJ)
        if at is not None:  # object (chunk, forward kernel tap t) at its slot; dX objects are flipped (tap 8 - t)
            ref_b = pack_objects(wt, wt.shape[0], wt.shape[1])
            used = np.zeros(obs, bool)
            ok_taps = True
            for (ch, t), sl in at[0].items():
                used[sl] = True
                ok_taps &= np.array_equal(got_b[:, sl], ref_b[:, ch, t if name == "forward" else 8 - t])
            ok_slots = bool(np.all(got_b[:, ~used] == 0xA5))
            print(f"step {step} pack {name} (stride 2): {'OK' if ok_taps and ok_slots else 'FAIL'} "
                  f"(objects equal {ok_taps}, slots kept {ok_slots})")
            if not (ok_taps and ok_slots):
                failures.append(f"{step} pack {name}")
            continue
        ref_b = pack_objects(wt, wt.shape[0], wt.shape[1])
        nc = wt.shape[1] // 64
        taps = got_b[:, :slot * nc].reshape(-1, nc, slot, OBJ)
        ok_taps = np.array_equal(taps[:, :, slot - 9:], ref_b)
        ok_slots = np.all(taps[:, :, :slot - 9] == 0xA5) and np.all(got_b[:, slot * nc:] == 0xA5)
        bad = int(np.sum(np.any(taps[:, :, slot - 9:] != ref_b, axis=-1)))
        print(f"step {step} pack {name}: {'OK' if ok_taps and ok_slots else 'FAIL'} "
              f"({bad} of {ref_b.shape[0] * ref_b.shape[1] * 9} objects differ, slots kept {ok_slots})")
        if not (ok_taps and ok_slots):
            failures.append(f"{step} pack {name}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
