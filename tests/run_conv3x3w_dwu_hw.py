#!/usr/bin/env python3
"""Hardware check of the conv program's dW mode (conv3x3w.py --dw) against an FP32 reference.

System python with pyxrt.  usage: run_conv3x3w_dwu_hw.py ART_DIR [B,H,W,Cin,Cout[,rows] ...]
ART_DIR holds conv3x3w.xclbin, the dW streams of every pass and g1_w18_c1 (the
small conv stream conv3x3w.ensure_dw_regs builds).  ",rows" passes X and dY as
NHWC rows (buffer row = padded grid row) instead of the packed layout.  A conv
dispatch before and after the dW ones must give bit-equal output: dW mode
rewrites memtile registers and must restore them.  DWU_TIME=1 adds timing.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import conv3x3w_host as h  # noqa: E402
from run_conv3x3w_dw_hw import dw_ref  # noqa: E402

TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


def rows_of(t, groups, wp):
    """NHWC rows, row q = padded grid pixel q, channels padded to 64."""
    B, C, H, W = t.shape
    cp = -(-C // 64) * 64
    g = np.zeros((B, H + 2, wp, cp), np.uint16)
    g[:, 1:H + 1, 1:W + 1, :C] = h.bf16_bits(t).transpose(0, 2, 3, 1)
    rows = np.zeros((groups * h.GROUP_OUT_ROWS + h.WIN_ROWS, cp), np.uint16)
    rows[:B * (H + 2) * wp] = g.reshape(-1, cp)
    return rows


def unpack_pass(cb, ci_pass, co_chunk, dw):
    """C rows [col*256 + q*64 + z*8 + r][64h + 8j + t] = the C object of core
    (col, q) as the kernel wrote it ([h][z][j][r][t]), whose first 12 KB are its
    fp32 tile [3 dx][4 ci blk][4 co blk][8 ci][8 co] (row q: input channels
    32(q % 2).., output channels 32(q // 2)..)."""
    Cout, Cin = dw.shape[:2]
    C = cb.reshape(-1, 128)[:2048]
    for col in range(6):
        c, dy = divmod(col, 3)
        ci0 = (2 * ci_pass + c) * 64
        for q in range(4):
            co0, ci1 = co_chunk * 64 + 32 * (q // 2), ci0 + 32 * (q % 2)
            if co0 >= Cout or ci1 >= Cin:
                continue
            obj = C[col * 256 + q * 64: col * 256 + q * 64 + 64].reshape(8, 8, 2, 8, 8)
            acc = np.ascontiguousarray(obj.transpose(2, 0, 3, 1, 4)).reshape(-1)
            acc = acc.view(np.float32)[:3072].reshape(3, 4, 4, 8, 8)
            for dx in range(3):
                blk = acc[dx].transpose(1, 3, 0, 2).reshape(32, 32)
                nco, nci = min(32, Cout - co0), min(32, Cin - ci1)
                dw[co0:co0 + nco, ci1:ci1 + nci, dy, dx] = blk[:nco, :nci]


def main():
    art = Path(sys.argv[1])
    specs = sys.argv[2:] or ["1,64,64,128,128"]
    dev = pyxrt.device(0)
    xb = pyxrt.xclbin(str(art / "conv3x3w.xclbin"))
    dev.register_xclbin(xb)
    ctx = pyxrt.hw_context(dev, xb.get_uuid())
    kern = pyxrt.kernel(ctx, "MLIR_AIE")

    def bo(nbytes, gid, data=None):
        # Instruction streams (group 1) need a cacheable BO.
        flags = pyxrt.bo.cacheable if gid == 1 else pyxrt.bo.host_only
        b = pyxrt.bo(dev, max(int(nbytes), 4096), flags, kern.group_id(gid))
        if data is not None:
            b.write(data.tobytes(), 0)
            b.sync(TO)
        return b

    def stream(key):
        a = np.fromfile(art / f"{key}.bin", dtype=np.uint32)
        return bo(a.nbytes, 1, a), len(a)

    rng = np.random.default_rng(0)
    # Conv sanity stream: B6 16x16 64->128 (groups 1, wp 18, one chunk).
    xc = h.bf16_value(h.bf16_bits(rng.standard_normal((6, 64, 16, 16), dtype=np.float32)))
    wc = h.bf16_value(h.bf16_bits(rng.standard_normal((128, 64, 3, 3), dtype=np.float32) * 0.05))
    xcp, wcp = h.pack_input(xc, 1), h.pack_weights(wc, 1, 0)
    cbo = [bo(xcp.nbytes, 3, xcp), bo(wcp.nbytes, 4, wcp)]
    c_n = h.GROUP_OUT_ROWS * h.N * 2
    cbo += [bo(c_n, 5), bo(4096, 6), bo(4096, 7)]
    conv_i = stream("g1_w18_c1")

    def conv():
        st = kern(3, conv_i[0], conv_i[1], *cbo).wait()
        cbo[2].sync(FROM)
        return st, np.frombuffer(cbo[2].read(c_n, 0), dtype=np.uint16).copy()

    ok = True
    st, y0 = conv()
    ok &= st == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
    for spec in specs:
        parts = spec.split(",")
        B, H, W, Cin, Cout = (int(v) for v in parts[:5])
        rows = len(parts) > 5 and parts[5] == "rows"
        wp, _, groups = h.geometry(B, H, W)
        chunks, cochunks = -(-Cin // 64), -(-Cout // 64)
        x = h.bf16_value(h.bf16_bits(rng.standard_normal((B, Cin, H, W), dtype=np.float32)))
        dy = h.bf16_value(h.bf16_bits(rng.standard_normal((B, Cout, H, W), dtype=np.float32)))
        if rows:
            xs, ds = rows_of(x, groups, wp), rows_of(dy, groups, wp)
            suffix = f"_xr{xs.shape[1]}_dr{ds.shape[1]}"
        else:
            xs, ds, suffix = h.pack_input(x, chunks), h.pack_input(dy, cochunks), ""
        bx, bd = bo(xs.nbytes, 3, xs), bo(ds.nbytes, 6, ds)
        bb, bc, bs = bo(4096, 4), bo(c_n, 5), bo(4096, 7)
        dw = np.zeros((Cout, Cin, 3, 3), np.float32)
        total = 0.0
        for ci_pass in range(-(-chunks // 2)):
            for co_chunk in range(cochunks):
                s = stream(f"g{groups}_w{wp}_c{chunks}_dw{cochunks}_{ci_pass}_{co_chunk}{suffix}")
                times = []
                for _ in range(6 if os.environ.get("DWU_TIME") else 1):
                    t0 = time.perf_counter()
                    st = kern(3, s[0], s[1], bx, bb, bc, bd, bs).wait()
                    times.append(time.perf_counter() - t0)
                    ok &= st == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
                total += np.median(times[1:] if len(times) > 1 else times)
                bc.sync(FROM)
                unpack_pass(np.frombuffer(bc.read(c_n, 0), dtype=np.uint16), ci_pass, co_chunk, dw)
        ref = dw_ref(x, dy)
        err = np.sqrt(((dw - ref) ** 2).mean() / (ref ** 2).mean())
        good = err < 2e-2  # bfp16 operands (separate dW program: ~9.4e-3 on this data)
        ok &= good
        print(f"dW mode B{B} {H}x{W} {Cin}->{Cout}{' rows' if rows else ''}: rel RMS {err:.2e}"
              f" {1e3 * total:.2f} ms {'OK' if good else 'FAIL'}", flush=True)
    st, y1 = conv()
    same = st == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED and np.array_equal(y0, y1)
    print("conv after dW mode:", "bit-equal" if same else "DIFFERENT", flush=True)
    ok &= same
    print("ALL OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
