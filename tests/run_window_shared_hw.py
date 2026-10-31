#!/usr/bin/env python3
"""Check window streams on the shared data path against the compatibility streams.

usage: run_window_shared_hw.py COMPAT_DIR ARTIFACT [ARTIFACT ...]

Each artifact (tests/build_window_shared_hw.py) replays one compatibility
stream's schedule. Both run on the same random inputs and initial outputs;
every buffer (X, B, C, Xe, S) must end bit-equal, over 3 replays of the shared
stream. COMPAT_DIR is a conv3x3w cache holding the stream and its program.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyxrt

compat, arts = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
dev = pyxrt.device(0)


def load(path):
    xclbin = pyxrt.xclbin(str(path))
    dev.register_xclbin(xclbin)
    return pyxrt.kernel(pyxrt.hw_context(dev, xclbin.get_uuid()), "MLIR_AIE")


def run(kernel, words, inputs):
    instr = pyxrt.bo(dev, words.nbytes, pyxrt.bo.cacheable, kernel.group_id(1))
    instr.write(words.tobytes(), 0)
    instr.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bos = []
    for i, data in enumerate(inputs):
        bo = pyxrt.bo(dev, max(4096, data.nbytes), pyxrt.bo.host_only, kernel.group_id(3 + i))
        bo.write(data.tobytes(), 0)
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        bos.append(bo)
    state = kernel(3, instr, len(words), *bos).wait(20000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise SystemExit(f"stream {state}")
    out = []
    for bo, data in zip(bos, inputs):
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        out.append(np.frombuffer(bo.read(data.nbytes, 0), np.uint8).copy())
    return out


rng = np.random.default_rng(0)
ok = True
for art in arts:
    lay = json.loads((art / "layout.json").read_text())
    sizes = lay["bytes"]
    # X and Xe as bf16 values of moderate size, B as random weight bytes with
    # a sane shared exponent, outputs poisoned.
    bf16 = lambda n: (rng.standard_normal(n // 2).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    b = rng.integers(0, 256, sizes[1], dtype=np.uint8)
    b[8::9] = rng.integers(118, 128, b[8::9].size, dtype=np.uint8)
    inputs = [bf16(sizes[0]), b, np.full(sizes[2], 0xA5, np.uint8), bf16(sizes[3]), np.full(sizes[4], 0xA5, np.uint8)]
    shared = load(art / "program.xclbin")
    words = np.fromfile(art / "program.bin", np.uint32)
    outs = [run(shared, words, inputs) for _ in range(3)]
    del shared
    old = load(compat / lay["compat_image"])
    ref = run(old, np.fromfile(compat / f"{lay['key']}.bin", np.uint32), inputs)
    del old
    # A coefficient stream drains its dummy cores' objects into Xe as scratch.
    if lay["stream"]["coef"]:
        for o in outs + [ref]:
            o[3] = o[3][:0]
    same = all(all(np.array_equal(a, b) for a, b in zip(o, outs[0])) for o in outs)
    unstable = sorted({name for o in outs[1:] for name, a, b in zip("X B C Xe S".split(), o, outs[0])
                       if not np.array_equal(a, b)})
    diff = [name for name, a, r in zip("X B C Xe S".split(), outs[0], ref) if not np.array_equal(a, r)]
    good = same and not diff
    ok &= good
    print(f"{lay['key']}: replays equal {same}{' ' + str(unstable) if unstable else ''}, differs from compat in {diff or 'nothing'} "
          f"{'OK' if good else 'FAIL'}", flush=True)
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
