#!/usr/bin/env python3
"""Hardware check of conv3x3w --fold / --unfold (DMA only): a global pool's
space to depth and its inverse broadcast, bit for bit, every other position
untouched (a sentinel).  fold: full-grid conv output rows of a 128-channel
block -> one row per sample on the 1 x 1 grid (padded pixel 9 b + 4),
pixel (y, x) at channel (y W + x) out_rs / (H W) + the block's offset;
unfold: a sample's row on the 1 x 1 grid (row 9 b, read at a channel
offset) -> every pixel of its full-grid conv output rows.

Runs with the system Python (pyxrt).
usage: run_conv3x3w_fold_hw.py ARTIFACT_DIR   (holds conv3x3w.xclbin and
g32_w4_c2_i128_o2048_h2, g32_w4_c2_i512_o128_j2 (2x2, 512 channels: B32),
g8_w9_c2_i128_o6272_h7, g8_w9_c2_i128_o128_j7 (7x7, 128 channels: B8)).
Add --selected for the same streams built with --engines copy --program none.
"""
import sys
from pathlib import Path
import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
from engine_catalogue import select_window_program

art = Path(sys.argv[1])
selection = select_window_program("copy", "none") if "--selected" in sys.argv[2:] else None
suffix = "__" + selection.identity if selection else ""
REGION = 1 << 28
SENT = 0x5A5A
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / (f"conv3x3w-{selection.identity}.xclbin" if selection else "conv3x3w.xclbin")))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kern = pyxrt.kernel(ctx, "MLIR_AIE")
failures = []


def bo(gid, data=None, nbytes=0, instr=False):
    if data is not None:
        nbytes = max(nbytes, np.ascontiguousarray(data).nbytes)
    b = pyxrt.bo(dev, max(nbytes, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only, kern.group_id(gid))
    if data is not None:
        b.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return b


def run(key, targets):
    """targets: argument -> (bo, byte offset); every DDR patch onto argument 0."""
    w = np.fromfile(art / f"{key}{suffix}.bin", np.uint32).copy()
    base = targets[0][0]
    i = 4
    while i + 11 < len(w):
        if (w[i] & 0xFF) == 0x81 and w[i + 1] == 48:
            arg = int(w[i + 8])
            if arg in targets:
                t, extra = targets[arg]
                off = (int(w[i + 10]) | (int(w[i + 11]) << 32)) % REGION
                v = (t.address() - base.address() + off + extra) & ((1 << 64) - 1)
                w[i + 8], w[i + 10], w[i + 11] = 0, v & 0xffffffff, v >> 32
            i += 12
        else:
            i += 1
    state = kern(3, bo(1, w, instr=True), len(w), base, base, base, base, base).wait(20000)
    return state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)
for B, H, C, blk in ((32, 2, 512, 1), (8, 7, 128, 0)):
    W, wp = H, H + 2
    ip, g = (H + 2) * wp, C  # full-grid rows per sample; a pixel's channel group on the 1 x 1 grid
    rs1 = H * W * C          # 1 x 1 grid row stride (fold output)
    # fold: block blk (128 channels) of the full grid's conv output rows
    xin = rng.integers(0, 0x7F00, (B * ip + 64, 128), dtype=np.uint16)
    out = bo(5, np.full((B * 9 + 8, rs1), SENT, np.uint16))
    ok = run(f"g{B}_w{wp}_c2_i128_o{rs1}_h{H}", {0: (bo(3, xin), 0), 2: (out, blk * 128 * 2)})
    out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    got = np.frombuffer(out.read((B * 9 + 8) * rs1 * 2, 0), np.uint16).reshape(-1, rs1)
    want = np.full_like(got, SENT)
    for b in range(B):
        for y in range(H):
            for x in range(W):
                c0 = (y * W + x) * g + blk * 128
                want[9 * b + 4, c0:c0 + 128] = xin[b * ip + y * wp + x]
    check(f"fold {H}x{W} B{B} block {blk}", ok and np.array_equal(got, want), f"{int((got != want).sum())} differ")
    # unfold: the 1 x 1 grid's conv output rows (row 9 b) of C channels, its
    # block blk -> every pixel of the full grid (rows of 128)
    src = rng.integers(0, 0x7F00, (B * 9 + 8, C), dtype=np.uint16)
    out = bo(5, np.full((B * ip + 64, 128), SENT, np.uint16))
    ok = run(f"g{B}_w{wp}_c2_i{C}_o128_j{H}", {0: (bo(3, src), blk * 128 * 2), 2: (out, 0)})
    out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    got = np.frombuffer(out.read((B * ip + 64) * 128 * 2, 0), np.uint16).reshape(-1, 128)
    want = np.full_like(got, SENT)
    for b in range(B):
        for y in range(H):
            for x in range(W):
                want[b * ip + y * wp + x] = src[9 * b, blk * 128:blk * 128 + 128]
    check(f"unfold {H}x{W} B{B} block {blk}", ok and np.array_equal(got, want), f"{int((got != want).sum())} differ")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
