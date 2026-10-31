"""Check window -> dW and dW -> window on one image and direct DDR rows.

Run with system Python/pyxrt after build_window_dw_hw.py. Window output is
bit-equal to the compatibility image. dW is checked against FP32 on the
producer's actual bf16 rows, not against a separately rounded network.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
import conv3x3w_host as h
from run_conv3x3w_dw_hw import unpack_pass


def bind_stream(words, targets, base):
    result = words.copy()
    i = 4
    while i + 11 < len(result):
        if int(result[i]) & 0xFF == 0x81 and int(result[i + 1]) == 48:
            arg = int(result[i + 8])
            offset = int(result[i + 10]) | int(result[i + 11]) << 32
            region, within = divmod(offset, 1 << 28)
            bo, shift = targets[arg][region]
            address = (bo.address() + shift + within - base.address()) & ((1 << 64) - 1)
            result[i + 8], result[i + 10], result[i + 11] = 0, address & 0xFFFFFFFF, address >> 32
            i += 12
        else:
            i += 1
    return result


def join(streams):
    header = streams[0][:4].copy()
    header[2] = sum(int(s[2]) for s in streams)
    header[3] = 16 + sum(s.nbytes - 16 for s in streams)
    return np.concatenate((header, *(s[4:] for s in streams)))


def reference_gradient(x, dy, pixels, wp):
    result = np.empty((128, 128, 3, 3), np.float32)
    gradient_rows = dy[wp + 1:wp + 1 + pixels]
    for row in range(3):
        for col in range(3):
            first = row * wp + col
            result[:, :, row, col] = gradient_rows.T @ x[first:first + pixels]
    return result


ap = argparse.ArgumentParser()
ap.add_argument("artifact", type=Path)
ap.add_argument("compat", type=Path)
args = ap.parse_args()
layout = json.loads((args.artifact / "layout.json").read_text())
window = layout["window"]
wp, rs, pixels = layout["wp"], layout["row_stride"], layout["groups"] * 2048
margin = wp + 1
sizes = window["bytes"]
x_elements = max(sizes[0] // 2, layout["dw_elements"][0])
y_elements = max(sizes[2] // 2 + margin * rs, layout["dw_elements"][1])
dev = pyxrt.device(0)


def load(path):
    image = pyxrt.xclbin(str(path))
    dev.register_xclbin(image)
    return pyxrt.kernel(pyxrt.hw_context(dev, image.get_uuid()), "MLIR_AIE")


kernel = load(args.artifact / "program.xclbin")
compat = load(args.compat / window["compat_image"])


def allocate(size, instruction=False, owner=kernel):
    return pyxrt.bo(dev, max(4096, size), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                    owner.group_id(1 if instruction else 3))


def put(bo, data):
    bo.write(data.tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


def get(bo, count, dtype):
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(bo.read(count * np.dtype(dtype).itemsize, 0), dtype).copy()


x, b, y, y_ref = allocate(x_elements * 2), allocate(sizes[1]), allocate(y_elements * 2), allocate(y_elements * 2)
gradient = allocate(layout["dw_elements"][2] * 4)
unused, stats, markers = allocate(max(sizes[3], 4096)), allocate(sizes[4]), allocate(128)
for bo, size in ((x, x_elements * 2), (b, sizes[1]), (y, y_elements * 2), (y_ref, y_elements * 2),
                 (gradient, layout["dw_elements"][2] * 4), (unused, max(sizes[3], 4096)), (stats, sizes[4]), (markers, 128)):
    put(bo, np.zeros(size, np.uint8))
base = x
window_targets = {0: [(x, 0)], 1: [(b, 0)], 2: [(y, 0)], 3: [(gradient, 0)],
                  4: [(stats, 0), (markers, 0)]}
reference_targets = {**window_targets, 2: [(y, margin * rs * 2)]}
window_words = bind_stream(np.fromfile(args.artifact / "window-reference.bin", np.uint32), reference_targets, base)
prefix = bind_stream(np.fromfile(args.artifact / "window-prefix.bin", np.uint32), window_targets, base)
dw_words = bind_stream(np.fromfile(args.artifact / "dw.bin", np.uint32), window_targets, base)
old_targets = {**window_targets, 2: [(y_ref, margin * rs * 2)], 3: [(unused, 0)]}
old_words = bind_stream(np.fromfile(args.compat / f"{window['key']}.bin", np.uint32), old_targets, base)


def dispatch(owner, words):
    instructions = allocate(words.nbytes, True, owner)
    put(instructions, words)
    state = owner(3, instructions, len(words), *([base] * 5)).wait(20000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f"mixed stream failed: {state}")


combined = {kind: bind_stream(np.fromfile(args.artifact / f"{kind}.bin", np.uint32), window_targets, base)
            for kind in ("window-dw", "dw-window")}
rng = np.random.default_rng(0)
previous_y = None
for step in range(3):
    values = rng.standard_normal((x_elements // rs, rs), dtype=np.float32) * 0.25
    bits = h.bf16_bits(values)
    x_values = h.bf16_value(bits)
    weights = np.zeros((128, 128, 3, 3), np.float32)
    weights[np.arange(128), np.arange(128), 1, 1] = 1 + step * 0.125
    put(x, bits)
    put(b, h.pack_weights(weights, 2))
    forward_first = step % 2 == 0
    streams = [prefix, window_words, dw_words] if forward_first else [dw_words, prefix, window_words]
    # Alternating generated and separately joined streams checks allocator
    # reuse as well as the existing submission-level composition contract.
    words = combined["window-dw" if forward_first else "dw-window"] if step < 2 else join(streams)
    dispatch(kernel, words)
    y_bits = get(y, y_elements, np.uint16).reshape(-1, rs)
    y_values = h.bf16_value(y_bits)
    raw = get(gradient, layout["dw_elements"][2], np.float32)
    actual = np.zeros((128, 128, 3, 3), np.float32)
    unpack_pass(raw, actual, 0, 0, 128, 128)
    expected = reference_gradient(x_values, y_values if forward_first else previous_y, pixels, wp)
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    dispatch(compat, old_words)
    expected_y = get(y_ref, y_elements, np.uint16).reshape(-1, rs)
    equal = np.array_equal(y_bits[margin:margin + pixels], expected_y[margin:margin + pixels])
    if not equal or not np.isfinite(error) or error > 0.02:
        raise AssertionError((step, "window bit-equal", equal, "dW relative RMS", float(error)))
    print(step, "window->dW" if forward_first else "dW->window", "window bit-equal", equal,
          "dW relative RMS", float(error), "OK", flush=True)
    previous_y = y_values
print("ALL OK")
