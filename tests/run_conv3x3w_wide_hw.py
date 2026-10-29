#!/usr/bin/env python3
"""Hardware check of a wide grid (W > 64): direct-input conv3x3w streams read
each core's window as 3 segments of 66 rows at stride wp (conv3x3w.py
`wide`).  Input rows hold junk in every padding position, so the prologue
(LeakyReLU(x * scale + shift)) must find the padding rows in the segments.
Against numpy on the same bf16 inputs; a 16x16 grid (one window) as control.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_wide_hw.py ARTIFACT_DIR
ARTIFACT_DIR holds conv3x3w.xclbin and, per case (B H W C): the key printed
for it (conv3x3w.py --groups G --wp W+2 --chunks C/64 --in-cin C --prologue 1
[--narrow 1]).
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

art = Path(sys.argv[1])
REGION = 1 << 28
SLOPE = 0.2
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / "conv3x3w.xclbin"))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kern = pyxrt.kernel(ctx, "MLIR_AIE")
bf = lambda x: h.bf16_value(h.bf16_bits(x))
rng = np.random.default_rng(0)
failures = []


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


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


for B, H, W, C in ((8, 16, 16, 128), (2, 96, 96, 128), (2, 96, 96, 64)):
    wp, m_total, groups = h.geometry(B, H, W)
    narrow = C == 64
    groups += groups % 2 if narrow else 0
    chunks = C // 64
    key = f"g{groups}_w{wp}_c{chunks}_i{C}_p" + ("_n" if narrow else "")
    span = 2 * wp + 66 if wp > 66 else h.WIN_ROWS
    rows = groups * h.GROUP_OUT_ROWS + span + wp + 1
    x = bf(rng.standard_normal((B, C, H, W), dtype=np.float32))
    w = bf(rng.standard_normal((C, C, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * C)))
    scale = bf(rng.uniform(0.5, 1.5, C).astype(np.float32))
    shift = bf(rng.uniform(-0.5, 0.5, C).astype(np.float32))
    # Direct rows (buffer row q = padded grid row q), junk 3.0 in every padding position.
    g = np.full((B, H + 2, wp, C), h.bf16_bits(np.array([3.0], np.float32))[0], np.uint16)
    g[:, 1:H + 1, 1:W + 1] = h.bf16_bits(x.transpose(0, 2, 3, 1))
    xin = np.zeros((rows, C), np.uint16)
    xin[:m_total] = g.reshape(m_total, C)
    objs = [h.prologue_object(scale[c * 64:(c + 1) * 64], shift[c * 64:(c + 1) * 64], SLOPE, B, H, W)
            for c in range(chunks)]
    wb = h.with_prologue(h.pack_weights(w, chunks), chunks, objs)
    out = bo(np.full(rows * C, 0x7fc0, np.uint16))
    margin = (wp + 1) * C * 2
    targets = {0: [(bo(xin), 0)], 1: [(bo(wb), 0)], 2: [(out, margin)]}
    ins = patched(np.fromfile(art / f"{key}.bin", np.uint32), targets, targets[0][0][0])
    kern(3, bo(ins, gid=1, instr=True), len(ins), *[targets[0][0][0]] * 5).wait(20000)
    got = h.bf16_value(get(out, rows * C * 2)).reshape(-1, C)[:m_total].reshape(B, H + 2, wp, C)  # row q = padded pixel q
    got = got[:, 1:H + 1, 1:W + 1].transpose(0, 3, 1, 2)
    a = x * scale[None, :, None, None] + shift[None, :, None, None]
    a = bf(np.maximum(a, SLOPE * a))
    ap = np.zeros((B, C, H + 2, W + 2))
    ap[:, :, 1:-1, 1:-1] = a
    ref = np.zeros((B, C, H, W))
    for dy in range(3):
        for dx in range(3):
            ref += np.einsum("bchw,oc->bohw", ap[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    e = float(np.sqrt((np.nan_to_num(got - ref, nan=1e3) ** 2).mean() / (ref ** 2).mean()))
    check(f"{key} (B{B} {H}x{W} C{C}) prologue conv vs numpy", e < 0.02, f"{100 * e:.2f} %")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
