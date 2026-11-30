"""Check window -> dW and dW -> window on one image and direct DDR rows.

Run with system Python/pyxrt after build_window_dw_hw.py. The window is an
identity convolution scaled by s (exact in bfp16), so its output is checked
bit for bit against window_reference: the A operand's bfp16 rounding times s,
rounded to bf16. dW is checked against FP32 on the producer's actual bf16
rows, not against a separately rounded network.
usage: run_window_dw_hw.py ARTIFACT
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
import conv3x3w_host as h
from generic_streams import COMPLETION_ARGUMENT, COMPLETION_BYTES, STREAM_ABI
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


def bfp16_rows(x):
    """The window's bfp16 A operand of direct rows: per pixel, blocks of 8
    channels share one exponent; each value rounds to nearest even onto a
    two's-complement 8-bit mantissa (-128..127) with 7 bits below the block
    maximum's leading bit. Only a value rounding above +127 moves the block to
    the next exponent: -127.5 stays as -128 (measured on the chip, 2026-11-09).
    """
    blocks = x.astype(np.float64).reshape(x.shape[0], -1, 8)
    exponent = np.frexp(np.abs(blocks).max(axis=2, keepdims=True))[1] - 7
    exponent = exponent + (np.rint(np.ldexp(blocks, -exponent)) > 127).any(axis=2, keepdims=True)
    lsb = np.ldexp(1.0, exponent)
    return (np.rint(blocks / lsb) * lsb).reshape(x.shape)


def window_reference(x_values, scale, margin, pixels):
    """Output rows margin.. of an identity conv scaled by `scale`: the centre
    tap reads input row margin + r for output row r. The product is exact in
    float32, the store rounds it to bf16 (nearest even). A zero product has no
    sign: the mantissa integer 0 is +0."""
    rows = bfp16_rows(x_values[margin:margin + pixels]) * scale
    bits = h.bf16_bits(rows.astype(np.float32))
    bits[bits == 0x8000] = 0
    return bits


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


def allocate(size, instruction=False, owner=kernel):
    return pyxrt.bo(dev, max(4096, size), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                    owner.group_id(1 if instruction else 3))


def put(bo, data):
    bo.write(data.tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


def get(bo, count, dtype):
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(bo.read(count * np.dtype(dtype).itemsize, 0), dtype).copy()


x, b, y = allocate(x_elements * 2), allocate(sizes[1]), allocate(y_elements * 2)
gradient = allocate(layout["dw_elements"][2] * 4)
stats, markers = allocate(sizes[4]), allocate(COMPLETION_BYTES)
for bo, size in ((x, x_elements * 2), (b, sizes[1]), (y, y_elements * 2),
                 (gradient, layout["dw_elements"][2] * 4), (stats, sizes[4]), (markers, COMPLETION_BYTES)):
    put(bo, np.zeros(size, np.uint8))
base = x
window_targets = {0: [(x, 0)], 1: [(b, 0)], 2: [(y, 0)], 3: [(gradient, 0)],
                  COMPLETION_ARGUMENT: [(stats, 0), (markers, 0)]}
reference_targets = {**window_targets, 2: [(y, margin * rs * 2)]}
window_words = bind_stream(np.fromfile(args.artifact / "window-reference.bin", np.uint32), reference_targets, base)
prefix = bind_stream(np.fromfile(args.artifact / "window-prefix.bin", np.uint32), window_targets, base)
dw_words = bind_stream(np.fromfile(args.artifact / "dw.bin", np.uint32), window_targets, base)


def dispatch(owner, words):
    instructions = allocate(words.nbytes, True, owner)
    put(instructions, words)
    state = owner(3, instructions, len(words), *([base] * STREAM_ABI["arguments"])).wait(20000)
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
    scale = 1 + step * 0.125
    weights[np.arange(128), np.arange(128), 1, 1] = scale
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
    expected_y = window_reference(x_values, scale, margin, pixels)
    equal = np.array_equal(y_bits[margin:margin + pixels], expected_y)
    if not equal or not np.isfinite(error) or error > 0.02:
        raise AssertionError((step, "window bit-equal", equal, "dW relative RMS", float(error)))
    print(step, "window->dW" if forward_first else "dW->window", "window bit-equal", equal,
          "dW relative RMS", float(error), "OK", flush=True)
    previous_y = y_values
print("ALL OK")
