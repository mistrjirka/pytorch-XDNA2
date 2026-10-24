#!/usr/bin/env python3
"""Hardware check of the conv3x3w prologue (stage 7, --prologue 1).

Runs with the system Python (pyxrt).  For each shape the _p stream reads raw
x and applies LeakyReLU(x * scale + shift) on the core; it must match the
plain stream on the host-transformed input (both BFP16 convs, so within the
rounding of the bf16 scale) and an FP32 conv of that input.  The padding of
the packed input is zero here, so this checks the transform and that padding
rows are zeroed again after it (else affine(0) = shift leaks into the border).

usage: run_conv3x3w_prologue_hw.py ARTIFACT_DIR [shape ...]   shape = B,H,W,Cin,Cout
ARTIFACT_DIR holds conv3x3w.xclbin and, per shape, <key>.bin and <key>_p.bin
(conv3x3w.py --batch B --height H --width W --chunks C [--prologue 1]).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

SLOPE = 0.2


def bf(x):
    return h.bf16_value(h.bf16_bits(x))


def conv_ref(x, w):
    B, C, H, W = x.shape
    xp = np.zeros((B, C, H + 2, W + 2), np.float32)
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((B, w.shape[0], H, W), np.float32)
    for dy in range(3):
        for dx in range(3):
            out += np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + H, dx:dx + W], w[:, :, dy, dx], optimize=True)
    return out


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))


def main():
    art = Path(sys.argv[1])
    shapes = [tuple(int(v) for v in s.split(",")) for s in sys.argv[2:]] or [(64, 16, 16, 128, 128)]
    dev = pyxrt.device(0)
    xclbin = pyxrt.xclbin(str(art / "conv3x3w.xclbin"))
    dev.register_xclbin(xclbin)
    ctx = pyxrt.hw_context(dev, xclbin.get_uuid())
    kern = pyxrt.kernel(ctx, "MLIR_AIE")

    def bo(data, gid):
        b = pyxrt.bo(dev, max(data.nbytes, 4096), pyxrt.bo.host_only, kern.group_id(gid))
        b.write(data.tobytes(), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return b

    rng = np.random.default_rng(0)
    ok = True
    for (B, H, W, Cin, Cout) in shapes:
        chunks = -(-Cin // h.K_STEP)
        wp, m_total, groups = h.geometry(B, H, W)
        key = f"g{groups}_w{wp}_c{chunks}"
        x = bf(rng.standard_normal((B, Cin, H, W), dtype=np.float32) * 2 + 0.5)
        w = bf(rng.standard_normal((Cout, Cin, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * Cin)))
        scale = (rng.standard_normal(Cin) * 0.5 + 1).astype(np.float32)
        shift = (rng.standard_normal(Cin) * 0.5).astype(np.float32)
        # Eager XDNA: BatchNorm in fp32 rounded to bf16, then LeakyReLU in bf16.
        z = bf(x * scale[None, :, None, None] + shift[None, :, None, None])
        z = bf(np.maximum(z, bf(z * SLOPE)))
        objects = [h.prologue_object(scale[c * 64:(c + 1) * 64], shift[c * 64:(c + 1) * 64], SLOPE, B, H, W)
                   for c in range(chunks)]
        c_elems = groups * h.GROUP_OUT_ROWS * h.N

        def run(stream, xin, prologue):
            instr = np.fromfile(art / f"{stream}.bin", dtype=np.uint32)
            bo_i = pyxrt.bo(dev, instr.nbytes, pyxrt.bo.cacheable, kern.group_id(1))
            bo_i.write(instr.tobytes(), 0)
            bo_i.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            bo_x = bo(h.pack_input(xin, chunks), 3)
            bo_c = pyxrt.bo(dev, c_elems * 2, pyxrt.bo.host_only, kern.group_id(5))
            outs, times, state = [], [], None
            for nb in range(-(-Cout // h.N)):
                bw = h.pack_weights(w, chunks, nb)
                bo_b = bo(h.with_prologue(bw, chunks, objects) if prologue else bw, 4)
                for _ in range(10):
                    t0 = time.perf_counter()
                    state = kern(3, bo_i, len(instr), bo_x, bo_b, bo_c, bo_c, bo_c).wait()  # Xe, S unused
                    times.append(time.perf_counter() - t0)
                bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                cbits = np.frombuffer(bo_c.read(c_elems * 2, 0), dtype=np.uint16)
                outs.append(h.unpack_output(cbits, B, H, W, min(h.N, Cout - nb * h.N)))
            return state, np.concatenate(outs, axis=1), 1e3 * min(times[1:])

        ref = conv_ref(z, w)
        s0, y0, ms0 = run(key, z, False)
        s1, y1, ms1 = run(key + "_p", x, True)
        good = (s0 == s1 == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED and rel(y1, ref) < 0.02
                and rel(y1, y0) < 0.01)
        ok &= good
        print(f"{key} Cin{Cin} Cout{Cout}: plain {ms0:.3f} ms, prologue {ms1:.3f} ms; rel RMS vs FP32 "
              f"{100 * rel(y1, ref):.2f}% (plain {100 * rel(y0, ref):.2f}%), vs plain {100 * rel(y1, y0):.2f}% "
              f"{'OK' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
