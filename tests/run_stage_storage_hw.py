"""Verify real unchanged engines, one dispatch per step and no host handoff."""
from pathlib import Path
import ast
import json
import sys
import numpy as np
import pyxrt
art = Path(sys.argv[1])
layout = json.loads((art / 'layout.json').read_text())
CHUNKS = layout['chunks']
CHUNK = 1024
IN_OBJ = 5120
OBJ = 9216
reference_file = Path(__file__).resolve().with_name('run_adam_hw.py')
tree = ast.parse(reference_file.read_text())
# Import only the existing pure reference functions, not their NPU driver.
helpers = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('bf16', 'f32', 'state', 'reference', 'pack_objects')], type_ignores=[])
exec(compile(helpers, str(reference_file), 'exec'))
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / 'program.xclbin'))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kernel = pyxrt.kernel(ctx, 'MLIR_AIE')


def upload(group, data, instructions=False):
    data = np.ascontiguousarray(data)
    bo = pyxrt.bo(dev, max(4096, data.nbytes), pyxrt.bo.cacheable if instructions else pyxrt.bo.host_only, kernel.group_id(group))
    store(bo, data)
    return bo


def store(bo, data):
    bo.write(np.ascontiguousarray(data).view(np.uint8).tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

rng = np.random.default_rng(42)
n = CHUNKS * CHUNK
p = bf16(0.1 + rng.standard_normal(n) * 0.01)
m = bf16(rng.standard_normal(n) * 0.0001)
v = bf16(np.abs(rng.standard_normal(n)) * 0.0001 + 1e-05)
g = np.zeros((CHUNKS, CHUNK), np.float32)
indices = (0, 1, 8, 9, 16, 17)
g[list(indices)] = np.nan
s = state(g, p, m, v)
work = np.full(layout['work_bytes'], 0xA5, np.uint8)
sbo = upload(5, s)
wbo = upload(6, work)
xbo = upload(3, np.zeros(66 * 64, np.uint16))
ybo = upload(4, np.zeros(64 * 32, np.uint16))
words = np.fromfile(art / 'program.bin', np.uint32)
ibo = upload(1, words, True)
lr, b1, b2, eps = (0.001, 0.9, 0.999, 1e-08)
for step, (wd, adamw) in enumerate(((0.0, False), (0.01, False), (0.01, True)), start=1):
    x = bf16(rng.standard_normal((66, 64)) * 0.1)
    y = bf16(rng.standard_normal((64, 32)) * 0.1)
    store(xbo, x.reshape(66, 8, 8).transpose(1, 0, 2))
    store(ybo, y.reshape(64, 4, 8).transpose(1, 0, 2))
    params = np.array([-lr / (1 - b1 ** step), 1 / np.sqrt(1 - b2 ** step), eps, 1 - b1, b2, 1 - b2, 0 if adamw else wd, 1 - lr * wd if adamw else 1], np.float32)
    work[:32] = params.view(np.uint8)
    store(wbo, work)
    status = kernel(3, ibo, len(words), xbo, ybo, sbo, wbo).wait(20000)
    if status != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(status)
    sbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    wbo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    s = np.frombuffer(sbo.read(layout['state_bytes'], 0), np.uint16).reshape(CHUNKS, IN_OBJ).copy()
    result = np.frombuffer(wbo.read(work.nbytes, 0), np.uint8).copy()
    actual_g = s[:, :2 * CHUNK].view(np.float32)
    exact_g = np.stack([f32(x)[dx:dx + 64].T @ f32(y) for dx in range(3)])
    exact_g = exact_g.reshape(3, 8, 8, 4, 8).transpose(0, 1, 3, 2, 4).reshape(6, CHUNK)
    gradient = actual_g[list(indices)]
    error = np.linalg.norm(gradient - exact_g) / np.linalg.norm(exact_g)
    mask = np.ones(CHUNKS, bool)
    mask[list(indices)] = False
    if not np.all(np.isfinite(gradient)) or error > 0.025 or np.any(actual_g[mask] != 0):
        raise AssertionError(f'dW/gradient scatter failed: RMS={error}, outside={np.count_nonzero(actual_g[mask])}')
    expected = reference(actual_g.reshape(-1), p, m, v, lr, b1, b2, eps, wd, step, adamw)
    got = tuple((s[:, (2 + i) * CHUNK:(3 + i) * CHUNK].reshape(-1).copy() for i in range(3)))
    for name, a, b in zip(('P', 'M', 'V'), got, expected):
        ulp = np.abs(a.astype(np.int32) - b.astype(np.int32))
        if not np.all(np.isfinite(f32(a))) or np.any(ulp > 1):
            raise AssertionError(f'Adam {name}: {np.count_nonzero(ulp > 1)} values exceed 1 ulp, maximum={ulp.max()}')
    p, m, v = got
    w = p[:144 * CHUNK].reshape(1, 2, 9, 4, 2, 4, 4, 8, 8)
    w = w.transpose(0, 3, 6, 8, 1, 4, 5, 7, 2).reshape(128, 128, 9)
    for name, base, weight in (('forward', layout['forward_base'], w), ('dX', layout['backward_base'], w.transpose(1, 0, 2)[:, :, ::-1].copy())):
        packed = result[base:base + layout['weight_bytes']].reshape(1, 21, OBJ)
        used = packed[:, :20].reshape(1, 2, 10, OBJ)
        ref = pack_objects(weight, 128, 128)
        if not np.array_equal(used[:, :, 1:], ref):
            bad = np.count_nonzero(used[:, :, 1:] != ref)
            raise AssertionError(f'{name} pack differs in {bad} bytes')
        if np.any(used[:, :, 0] != 0xA5) or np.any(packed[:, 20] != 0xA5):
            raise AssertionError(f'{name} pack overwrote a prologue/extra slot')
    if not np.array_equal(result[:10240], work[:10240]):
        raise AssertionError('parameter header overwritten')
    print(f'step {step}: dW RMS {error:.5f}, P/M/V within 1 ulp, forward/dX packing exact, reserved slots intact', flush=True)
print('MIXED DW ADAM PACK HARDWARE OK', flush=True)
