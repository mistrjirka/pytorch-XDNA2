#!/usr/bin/env python3
"""Check window streams on the shared data path against the compatibility streams.

usage: run_window_shared_hw.py COMPAT_DIR ARTIFACT [ARTIFACT ...] [--joined]

Each artifact (tests/build_window_shared_hw.py) replays one compatibility
stream's schedule. Both run on the same random inputs and initial outputs;
every buffer (X, B, C, Xe, S) must end bit-equal, over 3 replays of the shared
stream. ARTIFACT is a test directory or a shared cache's KEY.layout.json.
COMPAT_DIR is a conv3x3w cache holding the stream and its program.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyxrt

ap = argparse.ArgumentParser()
ap.add_argument("compat", type=Path)
ap.add_argument("artifacts", nargs="+", type=Path)
ap.add_argument("--joined", action="store_true", help="also alternate all streams in one submission on one image")
args = ap.parse_args()
compat, arts = args.compat, args.artifacts
dev = pyxrt.device(0)


def artifact_paths(artifact):
    if artifact.is_dir():
        return artifact / "layout.json", artifact / "program.xclbin", artifact / "program.bin"
    # The reusable builder's cache keeps one layout and stream per key, with
    # one image per program selection, rather than one directory per stream.
    layout = json.loads(artifact.read_text())
    return artifact, artifact.parent / layout["compat_image"], artifact.parent / f"{layout['key']}.bin"


artifacts = [artifact_paths(a) for a in arts]

def load(path):
    xclbin = pyxrt.xclbin(str(path))
    dev.register_xclbin(xclbin)
    return pyxrt.kernel(pyxrt.hw_context(dev, xclbin.get_uuid()), "MLIR_AIE")


def upload(kernel, group, data, instruction=False):
    bo = pyxrt.bo(dev, max(4096, data.nbytes), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                 kernel.group_id(group))
    bo.write(data.tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return bo


def dispatch(kernel, words, bos):
    instr = upload(kernel, 1, words, True)
    state = kernel(3, instr, len(words), *bos).wait(20000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise SystemExit(f"stream {state}")


def snapshot(bos, inputs):
    out = []
    for bo, data in zip(bos, inputs):
        bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        out.append(np.frombuffer(bo.read(data.nbytes, 0), np.uint8).copy())
    return out


def run(kernel, words, inputs, completion=None):
    bos = [upload(kernel, 3 + i, data) for i, data in enumerate(inputs)]
    if completion:
        scratch = upload(kernel, 3, np.zeros(completion["bytes"], np.uint8))
        words = patched(words, bos, bos[0], scratch, completion)
        dispatch(kernel, words, [bos[0]] * 5)
    else:
        dispatch(kernel, words, bos)
    return snapshot(bos, inputs)


def numerical_outputs(buffers, layout):
    result = list(buffers)
    if "completion_bytes" in layout:  # old standalone proofs put markers past Xe
        result[3] = result[3][:-layout["completion_bytes"]]
    # A coefficient stream drains its dummy cores' objects into Xe as scratch.
    if layout["stream"]["coef"]:
        result[3] = result[3][:0]
    return result


def patched(words, bos, base, scratch=None, completion=None):
    # Use the backend's any-BO binding: put every DDR_PATCH on argument zero
    # with its target BO's full offset relative to base (including regions).
    result = words.copy()
    i = 4
    while i + 11 < len(result):
        if int(result[i]) & 0xFF == 0x81 and result[i + 1] == 48:
            arg = int(result[i + 8])
            offset = int(result[i + 10]) | int(result[i + 11]) << 32
            target = bos[arg]
            if completion and arg == completion["argument"] and offset >= completion["region_bytes"]:
                offset -= completion["region_bytes"]
                if offset + 16 > completion["bytes"]:
                    raise ValueError("completion patch exceeds its scratch binding")
                target = scratch
            address = (target.address() - base.address() + offset) & ((1 << 64) - 1)
            result[i + 8], result[i + 10], result[i + 11] = 0, address & 0xFFFFFFFF, address >> 32
            i += 12
        else:
            i += 1
    return result


def joined_replays(cases):
    reports = [json.loads(image.with_suffix(".resources.json").read_text()) for _, image, _ in artifacts]
    images = [{(c["column"], c["row"]): c["elf_sha256"] for c in r["cores"]} for r in reports]
    if any(image != images[0] for image in images[1:]):
        raise ValueError("joined streams need identical core images")
    kernel = load(artifacts[0][1])
    buffers = [[upload(kernel, 3 + i, data) for i, data in enumerate(inputs)] for _, _, inputs, _ in cases]
    base = buffers[0][0]
    scratch = upload(kernel, 3, np.zeros(128, np.uint8))
    streams = [patched(words, bos, base, scratch, layout.get("completion"))
               for (layout, words, _, _), bos in zip(cases, buffers)]
    # Forward then reverse order exercises both directions of changed shapes,
    # modes and copy/object lock counts without a host boundary between stages.
    streams += streams[::-1]
    header = streams[0][:4].copy()
    header[2] = sum(int(s[2]) for s in streams)
    header[3] = 16 + sum(int(s[3]) - 16 for s in streams)
    words = np.concatenate([header, *(s[4:] for s in streams)]).astype(np.uint32)
    for repeat in range(3):
        dispatch(kernel, words, [base] * 5)
        for (layout, _, inputs, ref), bos in zip(cases, buffers):
            got = numerical_outputs(snapshot(bos, inputs), layout)
            if any(not np.array_equal(a, b) for a, b in zip(got, ref)):
                print(f"joined replay {repeat}: {layout['key']} FAIL", flush=True)
                return False
    print(f"joined {len(streams)} stages on one image: 3 replays bit-equal OK", flush=True)
    return True


rng = np.random.default_rng(0)
ok = True
cases = []
for layout_path, image_path, stream_path in artifacts:
    lay = json.loads(layout_path.read_text())
    sizes = lay["bytes"]
    # X and Xe as bf16 values of moderate size, B as random weight bytes with
    # a sane shared exponent, outputs poisoned.
    bf16 = lambda n: (rng.standard_normal(n // 2).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    b = rng.integers(0, 256, sizes[1], dtype=np.uint8)
    b[8::9] = rng.integers(118, 128, b[8::9].size, dtype=np.uint8)
    inputs = [bf16(sizes[0]), b, np.full(sizes[2], 0xA5, np.uint8), bf16(sizes[3]), np.full(sizes[4], 0xA5, np.uint8)]
    shared = load(image_path)
    words = np.fromfile(stream_path, np.uint32)
    outs = [run(shared, words, inputs, lay.get("completion")) for _ in range(3)]
    del shared
    old = load(compat / lay["compat_image"])
    ref = run(old, np.fromfile(compat / f"{lay['key']}.bin", np.uint32), inputs)
    del old
    outs = [numerical_outputs(o, lay) for o in outs]
    ref = numerical_outputs(ref, lay)
    if args.joined:
        cases.append((lay, words, inputs, ref))
    same = all(all(np.array_equal(a, b) for a, b in zip(o, outs[0])) for o in outs)
    unstable = sorted({name for o in outs[1:] for name, a, b in zip("X B C Xe S".split(), o, outs[0])
                       if not np.array_equal(a, b)})
    diff = [name for name, a, r in zip("X B C Xe S".split(), outs[0], ref) if not np.array_equal(a, r)]
    good = same and not diff
    ok &= good
    print(f"{lay['key']}: replays equal {same}{' ' + str(unstable) if unstable else ''}, differs from compat in {diff or 'nothing'} "
          f"{'OK' if good else 'FAIL'}", flush=True)
if args.joined:
    ok = joined_replays(cases) and ok
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
