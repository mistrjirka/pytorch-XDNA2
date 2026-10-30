"""Check full dW, optimizer state and both packs, reusing one image across shapes."""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import pyxrt

ap = argparse.ArgumentParser()
ap.add_argument("artifacts", nargs="+", type=Path)
args = ap.parse_args()
layouts = [json.loads((path / "layout.json").read_text()) for path in args.artifacts]
first = layouts[0]
reports = [json.loads((path / "program.resources.json").read_text()) for path in args.artifacts]
core_images = [{(core["column"], core["row"]): core["elf_sha256"] for core in report["cores"]}
               for report in reports]
if any(image != core_images[0] for image in core_images[1:]):
    raise ValueError("shape streams must retain identical linked core images")
CHUNKS, CHUNK, IN_OBJ, OBJ = first["chunks"], 1024, 5120, 9216
for layout in layouts:
    for key in ("chunks", "state_bytes", "work_bytes", "forward_base", "backward_base", "weight_bytes", "core_arena_bytes", "memory_arena_bytes"):
        if layout[key] != first[key]:
            raise ValueError("streams need the same state and weight-buffer contract")
reference_file = Path(__file__).with_name("run_adam_hw.py")
tree = ast.parse(reference_file.read_text())
helpers = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                          and node.name in ("bf16", "f32", "state", "reference", "pack_objects")], type_ignores=[])
exec(compile(helpers, str(reference_file), "exec"))

dev = pyxrt.device(0)
image = pyxrt.xclbin(str(args.artifacts[0] / "program.xclbin"))
dev.register_xclbin(image)
context = pyxrt.hw_context(dev, image.get_uuid())
kernel = pyxrt.kernel(context, "MLIR_AIE")


def store(bo, data):
    data = np.ascontiguousarray(data)
    bo.write(data.view(np.uint8).tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, data.nbytes, 0)


def upload(group, data, instruction=False):
    data = np.ascontiguousarray(data)
    bo = pyxrt.bo(dev, max(4096, data.nbytes), pyxrt.bo.cacheable if instruction else pyxrt.bo.host_only,
                  kernel.group_id(group))
    store(bo, data)
    return bo


rng = np.random.default_rng(42)
n = CHUNKS * CHUNK
p = bf16(0.1 + rng.standard_normal(n) * 0.01)
m = bf16(rng.standard_normal(n) * 1e-4)
v = bf16(np.abs(rng.standard_normal(n)) * 1e-4 + 1e-5)
g = np.zeros((CHUNKS, CHUNK), np.float32)
g[:144] = np.nan
sbo = upload(5, state(g, p, m, v))
wbo = upload(6, np.full(first["work_bytes"], 0xA5, np.uint8))
xbo = upload(3, np.zeros((max(l["x_rows"] for l in layouts), 128), np.uint16))
ybo = upload(4, np.zeros((max(l["y_rows"] for l in layouts), 128), np.uint16))
instructions = []
for artifact in args.artifacts:
    words = np.fromfile(artifact / "program.bin", np.uint32)
    instructions.append((upload(1, words, True), len(words)))
lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
for index in range(3 * len(layouts)):
    layout = layouts[index % len(layouts)]
    ibo, word_count = instructions[index % len(layouts)]
    height, width = layout["height"], layout["width"]
    step = index + 1
    wd, adamw = ((0.0, False), (0.01, False), (0.01, True))[index % 3]
    x = bf16(rng.standard_normal((height, width, 128)) * 0.1)
    y = bf16(rng.standard_normal((height, width, 128)) * 0.1)
    xp, yp = np.pad(x, ((1, 1), (1, 1), (0, 0))), np.pad(y, ((1, 1), (1, 1), (0, 0)))
    for bo, rows, padded in ((xbo, layout["x_rows"], xp), (ybo, layout["y_rows"], yp)):
        flat = np.zeros((rows, 128), np.uint16)
        data = padded.reshape(-1, 128)
        count = min(rows, len(data))
        flat[:count] = data[:count]
        store(bo, flat)
    params = np.array([-lr / (1 - b1 ** step), 1 / np.sqrt(1 - b2 ** step), eps,
                       1 - b1, b2, 1 - b2, 0.0 if adamw else wd, 1 - lr * wd if adamw else 1], np.float32)
    header = np.full(40960, 0xA5, np.uint8)
    for row in range(4):
        header[row * 10240:row * 10240 + 32] = params.view(np.uint8)
    # Do not upload the packed weights or optimizer state between steps.
    store(wbo, header)
    status = kernel(3, ibo, word_count, xbo, ybo, sbo, wbo).wait(20000)
    if status != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        sbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        wbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        seen = np.frombuffer(sbo.read(first["state_bytes"], 0), np.uint16).reshape(CHUNKS, IN_OBJ)
        gradients = seen[:, :2048].view(np.float32)
        partial = np.frombuffer(wbo.read(first["work_bytes"], 0), np.uint8)
        print("finite G per chunk", np.sum(np.isfinite(gradients), axis=1).tolist(), flush=True)
        print("changed P/M/V", [int(np.count_nonzero(seen[:, (2+i)*1024:(3+i)*1024].reshape(-1) != old))
                                  for i, old in enumerate((p,m,v))], flush=True)
        changed_m = np.count_nonzero(seen[:, 3072:4096] != m.reshape(CHUNKS, 1024), axis=1)
        print("M changes by round/column/row", changed_m.reshape(-1, 8, 4).tolist(), flush=True)
        cpu = np.stack([f32(xp)[dy:dy+height, dx:dx+width].reshape(-1,128).T @ f32(y).reshape(-1,128)
                        for dy in range(3) for dx in range(3)], axis=-1).transpose(1,0,2)
        cpu = cpu.reshape(1,4,4,8,2,2,4,8,9).transpose(0,4,8,1,5,6,2,7,3).reshape(144,1024)
        print("completed dW RMS", float(np.linalg.norm(gradients[:144]-cpu)/np.linalg.norm(cpu)), flush=True)
        print("packed bytes written", [int(np.count_nonzero(partial[first[key]:first[key]+first["weight_bytes"]] != 0xA5))
                                       for key in ("forward_base", "backward_base")], flush=True)
        raise RuntimeError(f"mixed array dispatch {step}: {status}")
    sbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    wbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    s = np.frombuffer(sbo.read(first["state_bytes"], 0), np.uint16).reshape(CHUNKS, IN_OBJ).copy()
    result = np.frombuffer(wbo.read(first["work_bytes"], 0), np.uint8).copy()
    actual_g = s[:, :2048].view(np.float32)
    exact = np.stack([f32(xp)[dy:dy + height, dx:dx + width].reshape(-1, 128).T @ f32(y).reshape(-1, 128)
                      for dy in range(3) for dx in range(3)], axis=-1).transpose(1, 0, 2)
    exact = exact.reshape(1, 4, 4, 8, 2, 2, 4, 8, 9).transpose(0, 4, 8, 1, 5, 6, 2, 7, 3).reshape(144, 1024)
    error = np.linalg.norm(actual_g[:144] - exact) / np.linalg.norm(exact)
    if not np.all(np.isfinite(actual_g)) or error > 0.025 or np.any(actual_g[144:] != 0):
        raise AssertionError(f"full gradient/scatter: RMS {error}, padding {np.count_nonzero(actual_g[144:])}")
    expected = reference(actual_g.reshape(-1), p, m, v, lr, b1, b2, eps, wd, step, adamw)
    got = tuple(s[:, (2 + i) * CHUNK:(3 + i) * CHUNK].reshape(-1).copy() for i in range(3))
    for name, a, b in zip(("P", "M", "V"), got, expected):
        ulp = np.abs(a.astype(np.int32) - b.astype(np.int32))
        if not np.all(np.isfinite(f32(a))) or np.any(ulp > 1):
            raise AssertionError(f"{name}: {np.count_nonzero(ulp > 1)} values exceed one ulp, max {ulp.max()}")
    p, m, v = got
    weight = p[:144 * 1024].reshape(1, 2, 9, 4, 2, 4, 4, 8, 8)
    weight = weight.transpose(0, 3, 6, 8, 1, 4, 5, 7, 2).reshape(128, 128, 9)
    for name, base, w in (("forward", first["forward_base"], weight),
                           ("dX", first["backward_base"], weight.transpose(1, 0, 2)[:, :, ::-1].copy())):
        packed = result[base:base + first["weight_bytes"]].reshape(1, 21, OBJ)
        taps = packed[:, :20].reshape(1, 2, 10, OBJ)
        if not np.array_equal(taps[:, :, 1:], pack_objects(w, 128, 128)):
            raise AssertionError(f"{name} packed weights differ")
        if np.any(taps[:, :, 0] != 0xA5) or np.any(packed[:, 20] != 0xA5):
            raise AssertionError(f"{name} overwrote reserved slots")
    if not np.array_equal(result[:40960], header):
        raise AssertionError("parameter headers overwritten")
    print(f"step {step}, {height}x{width}, {layout['steps']} dW chunks: full gradient RMS {error:.5f}, "
          "P/M/V within one ulp, both packs exact", flush=True)
print("FULL ARRAY NUMERICAL COMPOSITION OK, ONE LOADED IMAGE", flush=True)
