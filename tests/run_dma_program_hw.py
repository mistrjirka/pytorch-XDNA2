"""Six-column two-input producer -> eight-column consumer plus NPU-only copy."""
from pathlib import Path
import sys
import numpy as np
import pyxrt
art = Path(sys.argv[1])
dev = pyxrt.device(0)
xb = pyxrt.xclbin(str(art / 'program.xclbin'))
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kernel = pyxrt.kernel(ctx, 'MLIR_AIE')

def upload(group, data, instructions=False):
    data = np.ascontiguousarray(data)
    flags = pyxrt.bo.cacheable if instructions else pyxrt.bo.host_only
    result = pyxrt.bo(dev, max(4096, data.nbytes), flags, kernel.group_id(group))
    result.write(data.view(np.uint8).tobytes(), 0)
    result.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return result
source = np.arange(2112, dtype=np.int32) + 13
seed = np.arange(2048, dtype=np.int32) + 1000
producer = seed.reshape(8, 4, 64).copy()
for col in range(6):
    for row in range(4):
        producer[col, row, :16] = source[256 * col:256 * col + 16] + source[2048 + 16 * row:2048 + 16 * row + 16] + col + row + 1
expected = np.concatenate([(producer * 2).reshape(-1), producer[:, 0, :48].reshape(-1)])
a, b = (upload(3, source), upload(4, seed))
c = upload(5, np.full(2432, -1, dtype=np.int32))
words = np.fromfile(art / 'program.bin', np.uint32)
instr = upload(1, words, True)
for repeat in range(3):
    state = kernel(3, instr, len(words), a, b, c).wait(20000)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        seen = np.frombuffer(b.read(seed.nbytes, 0), np.int32).reshape(8, 4, 64)
        print('producer column/row prefixes', seen[:, :, :2].tolist(), flush=True)
        raise RuntimeError(f'full-array reuse dispatch ended with {state}')
    c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    got = np.frombuffer(c.read(expected.nbytes, 0), np.int32).copy()
    if not np.array_equal(got, expected):
        bad = np.flatnonzero(got != expected)
        raise AssertionError(f'repeat {repeat}: {len(bad)} mismatches, first {bad[:8].tolist()}, got={got[bad[:8]].tolist()}, expected={expected[bad[:8]].tolist()}')
    print(f'repeat {repeat}: six-column X/dY broadcasts -> 32-core state split + three-frame DMA copy, exact', flush=True)
print('FULL ARRAY REUSE HARDWARE OK', flush=True)
