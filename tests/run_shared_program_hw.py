"""Check generic dispatch and a direct window -> dW -> Adam/pack submission."""
import ast
from pathlib import Path
import runpy
import sys

import numpy as np

# Reuse the independent compatibility and changed-order checks, including the
# same loaded generic kernel and its BO helpers. Do not load a second context.
context = runpy.run_path(str(Path(__file__).with_name("run_window_dw_hw.py")))
layout = context["layout"]
optimizer = layout.get("optimizer")
if optimizer is None:
    raise ValueError("this check needs the optimizer engine in the image")
CHUNKS, CHUNK, IN_OBJ, OBJ = optimizer["chunks"], 1024, 5120, 9216
reference_file = Path(__file__).with_name("run_adam_hw.py")
tree = ast.parse(reference_file.read_text())
helpers = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                          and node.name in ("bf16", "f32", "state", "reference", "pack_objects")], type_ignores=[])
exec(compile(helpers, str(reference_file), "exec"))
allocate, put, get = (context[name] for name in ("allocate", "put", "get"))
x, b, y = (context[name] for name in ("x", "b", "y"))
bind_stream, join = context["bind_stream"], context["join"]
artifact = context["args"].artifact
sizes = optimizer["bytes"]
sbo, pbo, fbo, dbo = (allocate(sizes[i]) for i in (0, 1, 3, 4))
rng = np.random.default_rng(42)
n = CHUNKS * CHUNK
p = bf16(0.1 + rng.standard_normal(n) * 0.01)
m = bf16(rng.standard_normal(n) * 1e-4)
v = bf16(np.abs(rng.standard_normal(n)) * 1e-4 + 1e-5)
g = np.zeros((CHUNKS, CHUNK), np.float32)
g[:144] = np.nan
put(sbo, state(g, p, m, v))
for bo, size in ((pbo, sizes[1]), (fbo, sizes[3]), (dbo, sizes[4])):
    put(bo, np.full(size, 0xA5, np.uint8))
window_targets = {**context["window_targets"], 3: [(sbo, 0)]}
optimizer_targets = {0: [(sbo, 0)], 1: [(pbo, 0)], 2: [(sbo, 0)], 3: [(fbo, 0)],
                     4: [(dbo, 0), (context["markers"], 0)]}
catalogue = layout.get("catalogue_streams")
if catalogue:
    window_only = {**window_targets, 2: [(y, context["margin"] * context["rs"] * 2)]}
    gradient_only = {0: [(x, 0)], 1: [(y, 0)], 2: [(sbo, 0)], 4: [(context["markers"], 0), (context["markers"], 0)]}
    words = join([bind_stream(np.fromfile(artifact / (catalogue["conv3x3w"] + ".bin"), np.uint32), window_only, x),
                  bind_stream(np.fromfile(artifact / (catalogue["conv3x3w_dw"] + ".bin"), np.uint32), gradient_only, x),
                  bind_stream(np.fromfile(artifact / (catalogue["adam"] + ".bin"), np.uint32), optimizer_targets, x)])
else:
    words = join([bind_stream(np.fromfile(artifact / "window-dw-gstate.bin", np.uint32), window_targets, x),
                  bind_stream(np.fromfile(artifact / "optimizer.bin", np.uint32), optimizer_targets, x)])
lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8


def weight_order(chunks):
    return chunks[:144].reshape(1, 2, 9, 4, 2, 4, 4, 8, 8).transpose(0, 3, 6, 8, 1, 4, 5, 7, 2).reshape(128, 128, 9)


for step, (wd, adamw) in enumerate(((0.0, False), (0.01, False), (0.01, True)), 1):
    values = bf16(rng.standard_normal((context["x_elements"] // 128, 128)) * 0.1)
    put(x, values)
    weights = np.zeros((128, 128, 3, 3), np.float32)
    weights[np.arange(128), np.arange(128), 1, 1] = 0.5 + step * 0.125
    put(b, context["h"].pack_weights(weights, 2))
    params = np.array([-lr / (1 - b1 ** step), 1 / np.sqrt(1 - b2 ** step), eps,
                       1 - b1, b2, 1 - b2, 0 if adamw else wd, 1 - lr * wd if adamw else 1], np.float32)
    header = np.full(4 * IN_OBJ * 2, 0xA5, np.uint8)
    for row in range(4):
        header[row * IN_OBJ * 2:row * IN_OBJ * 2 + 32] = params.view(np.uint8)
    put(pbo, header)
    # Patch and join once above. No state/gradient read, copy or conversion
    # occurs between these engines. Only small scalar headers change per step.
    context["dispatch"](context["kernel"], words)
    result = get(sbo, CHUNKS * IN_OBJ, np.uint16).reshape(CHUNKS, IN_OBJ)
    actual_g = result[:, :2 * CHUNK].copy().view(np.float32)
    actual_y = f32(get(y, context["y_elements"], np.uint16)).reshape(-1, 128)
    exact = context["reference_gradient"](f32(values), actual_y, context["pixels"], context["wp"]).reshape(128, 128, 9)
    error = np.linalg.norm(weight_order(actual_g) - exact) / np.linalg.norm(exact)
    if not np.all(np.isfinite(actual_g)) or error > 0.025 or np.any(actual_g[144:] != 0):
        raise AssertionError(f"direct gradient: RMS {error}, invalid padding")
    expected = reference(actual_g.reshape(-1), p, m, v, lr, b1, b2, eps, wd, step, adamw)
    got = tuple(result[:, (2 + i) * CHUNK:(3 + i) * CHUNK].reshape(-1).copy() for i in range(3))
    for name, actual, wanted in zip(("P", "M", "V"), got, expected):
        if not np.all(np.isfinite(f32(actual))) or np.any(np.abs(actual.astype(np.int32) - wanted.astype(np.int32)) > 1):
            raise AssertionError(f"{name} exceeds one bf16 ulp")
    p, m, v = got
    weights = weight_order(p.reshape(CHUNKS, CHUNK))
    for name, bo, size, weight in (("forward", fbo, sizes[3], weights),
                                   ("dX", dbo, sizes[4], weights.transpose(1, 0, 2)[:, :, ::-1].copy())):
        packed = get(bo, size, np.uint8).reshape(1, 21, OBJ)
        used = packed[:, :20].reshape(1, 2, 10, OBJ)
        if not np.array_equal(used[:, :, 1:], pack_objects(weight, 128, 128)):
            raise AssertionError(f"{name} pack differs")
        if np.any(used[:, :, 0] != 0xA5) or np.any(packed[:, 20] != 0xA5):
            raise AssertionError(f"{name} reserved slots overwritten")
    if not np.array_equal(get(pbo, len(header), np.uint8), header):
        raise AssertionError("parameter headers overwritten")
    print(f"generic step {step}: direct G RMS {error:.5f}, P/M/V within one ulp, both packs exact", flush=True)
print("GENERIC WINDOW DW ADAM PACK OK", flush=True)
