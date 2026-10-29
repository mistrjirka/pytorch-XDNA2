#!/usr/bin/env python3
"""Hardware check of the Adam engine (xdna_train/_designs/adam.py): a
parameter's state in chunks [G fp32 | P | M | V bf16], 3 steps (Adam, then
AdamW), each against torch's fused Adam math in float32 from the NPU's own
previous state (so only one step's rounding is compared): every P, M, V
within 1 bf16 ulp, most bit-exact; without weight decay a zero gradient
keeps zero moments zero (sqrt(0) must not give NaN).

Runs with the system Python (pyxrt).
usage: run_adam_hw.py ARTIFACT_DIR [CHUNKS]   (holds adam.xclbin and
n<CHUNKS>.bin: adam.py --chunks CHUNKS, default 64)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyxrt

art = Path(sys.argv[1])
CHUNKS, CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 64, 1024
N = CHUNKS * CHUNK
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / "adam.xclbin"))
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
    s = np.zeros((CHUNKS, 5 * CHUNK), np.uint16)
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


ins = np.fromfile(art / f"n{CHUNKS}.bin", dtype=np.uint32)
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
    sbo = bo(s.nbytes, 3, s)
    obo = bo(s.nbytes, 5, s)
    prm = np.array([-lr / (1 - b1 ** step), 1 / np.sqrt(1 - b2 ** step), eps, 1 - b1, b2, 1 - b2,
                    0.0 if adamw else wd, 1 - lr * wd if adamw else 1.0], np.float32)
    pbo = bo(prm.nbytes, 4, prm)
    t0 = time.perf_counter()
    k(3, ibo, len(ins), sbo, pbo, obo).wait(20000)
    ms = 1e3 * (time.perf_counter() - t0)
    obo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    o = np.frombuffer(obo.read(s.nbytes, 0), np.uint16).reshape(CHUNKS, 5 * CHUNK)
    got = [o[:, (2 + i) * CHUNK:(3 + i) * CHUNK].reshape(N) for i in range(3)]
    ref = reference(g, p, m, v, lr, b1, b2, eps, wd, step, adamw)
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
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
