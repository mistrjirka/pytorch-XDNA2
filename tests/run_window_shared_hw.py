#!/usr/bin/env python3
"""Check plain conv windows on the shared data path against the compatibility stream.

usage: run_window_shared_hw.py COMPAT_DIR ARTIFACT [ARTIFACT ...]

Loads only the first artifact's image and replays every artifact's stream on
it (shapes are runtime data). Each output must be bit-equal to the
compatibility stream on the same inputs (COMPAT_DIR: a conv3x3w cache with
conv3x3w.xclbin and g<groups>_w<wp>_c<chunks>.bin) and close to FP32.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402
from run_conv3x3w_hw import conv_ref  # noqa: E402

compat, arts = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
reports = [json.loads((a / "program.resources.json").read_text()) for a in arts]
images = [{(c["column"], c["row"]): c["elf_sha256"] for c in r["cores"]} for r in reports]
if any(i != images[0] for i in images[1:]):
    raise SystemExit("shape streams must keep identical linked core images")
dev = pyxrt.device(0)


def load(path):
    xclbin = pyxrt.xclbin(str(path))
    dev.register_xclbin(xclbin)
    return pyxrt.kernel(pyxrt.hw_context(dev, xclbin.get_uuid()), "MLIR_AIE")


shared, old = load(arts[0] / "program.xclbin"), load(compat / "conv3x3w.xclbin")


def bo(kernel, group, data, instruction=False):
    data = np.ascontiguousarray(data)
    b = pyxrt.bo(dev, max(4096, data.nbytes), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                 kernel.group_id(group))
    b.write(data.view(np.uint8).tobytes(), 0)
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return b


def read(b, n):
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(b.read(n, 0), np.uint16).copy()


rng = np.random.default_rng(0)
ok = True
for art in arts:
    lay = json.loads((art / "layout.json").read_text())
    B, H, W, chunks, groups = lay["batch"], lay["height"], lay["width"], lay["chunks"], lay["groups"]
    cin, cout = chunks * h.K_STEP, h.N
    x = rng.standard_normal((B, cin, H, W), dtype=np.float32)
    w = rng.standard_normal((cout, cin, 3, 3), dtype=np.float32) * np.sqrt(2.0 / (9 * cin))
    xb, wb = h.bf16_value(h.bf16_bits(x)), h.bf16_value(h.bf16_bits(w))
    xs, bw = h.pack_input(xb, chunks), h.pack_weights(wb, chunks, 0)
    assert xs.nbytes == lay["x_bytes"] and bw.nbytes == lay["b_bytes"], (xs.nbytes, bw.nbytes)
    n = lay["c_bytes"]
    words = np.fromfile(art / "program.bin", np.uint32)
    outs = []
    for _ in range(3):  # replays, the output poisoned before each
        args = [bo(shared, 1, words, True), len(words), bo(shared, 3, xs), bo(shared, 4, bw),
                bo(shared, 5, np.full(n, 0xFF, np.uint8))]
        state = shared(3, *args).wait(20000)
        outs.append(read(args[4], n))
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise SystemExit(f"{art.name}: shared stream {state}")
    key = f"g{groups}_w{lay['wp']}_c{chunks}"
    ow = np.fromfile(compat / f"{key}.bin", np.uint32)
    oc = bo(old, 5, np.full(n, 0xFF, np.uint8))
    old(3, bo(old, 1, ow, True), len(ow), bo(old, 3, xs), bo(old, 4, bw), oc, oc, oc).wait(20000)
    ref_bits = read(oc, n)
    y = h.unpack_output(outs[0], B, H, W, cout)
    ref = conv_ref(xb, wb)
    err = float(np.sqrt(((y - ref) ** 2).mean() / (ref ** 2).mean()))
    same = all(np.array_equal(o, outs[0]) for o in outs)
    valid = np.array_equal(h.unpack_output(outs[0], B, H, W, cout), h.unpack_output(ref_bits, B, H, W, cout))
    good = same and valid and err < 0.02
    ok &= good
    print(f"{art.name} {key}: replays equal {same}, bit-equal to compat {valid}, rel err {err:.4f} "
          f"{'OK' if good else 'FAIL'}", flush=True)
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
