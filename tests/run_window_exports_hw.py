"""Run the production export streams of build_window_exports_hw.py on one image.

System Python with pyxrt. usage: run_window_exports_hw.py IMAGE_DIR HOST_DIR OUT
HOST_DIR holds unary_exports_host.so (packet encoder) and window_exports_host.so
(relocation). Writes OUT/<case>.npz for check_window_exports.py. Each stream
runs three times on fresh guard bytes; outputs must repeat exactly and inputs
must stay unchanged.
"""
from pathlib import Path
import ctypes, json, struct, sys
import numpy as np
import pyxrt

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / 'tests'))
from generic_streams import COMPLETION_ARGUMENT, COMPLETION_BYTES
from unary_exports_support import encode_exports, load_host

image_dir, host_dir, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True)
packets = load_host(host_dir / 'unary_exports_host.so')
binder = ctypes.CDLL(str(host_dir / 'window_exports_host.so'))
binder.window_exports_relocate.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_uint64,
                                           ctypes.POINTER(ctypes.c_uint64)]
binder.window_exports_relocate.restype = ctypes.c_int
binder.window_exports_packet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_uint, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_int64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                         ctypes.c_size_t]
binder.window_exports_packet.restype = ctypes.c_int
cases = json.loads((image_dir / 'cases.json').read_text())
GUARD = 0x7fc1
WP, HEIGHT, BATCH = 18, 16, 12
IMAGE = (HEIGHT + 2) * WP
TOTAL = BATCH * IMAGE
u32 = lambda value: struct.unpack('<I', struct.pack('<f', value))[0]

device = pyxrt.device(0)
xclbin = pyxrt.xclbin(str(image_dir / 'program.xclbin'))
device.register_xclbin(xclbin)
context = pyxrt.hw_context(device, xclbin.get_uuid())
kernel = pyxrt.kernel(context, 'MLIR_AIE')


def allocate(size, instr=False):
    return pyxrt.bo(device, max(size, 4096), pyxrt.bo.cacheable if instr else pyxrt.bo.host_only,
                    kernel.group_id(1 if instr else 3))


def put(bo, array):
    bo.write(array.tobytes(), 0)
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


def get(bo, size, dtype=np.uint16):
    bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(bo.read(size, 0), dtype).copy()


rng = np.random.default_rng(7)


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def weights(objects):
    # Records of one exponent byte and eight int8 mantissas: 2^-12 scale, finite.
    records = np.zeros((objects * 1024, 9), np.uint8)
    records[:, 0] = 121
    records[:, 1:] = rng.integers(-64, 65, (objects * 1024, 8)).astype(np.int8).view(np.uint8)
    return records.reshape(-1)


def packet(record):
    """The production writer (window_exports.h), checked against the fixture encoder."""
    shape, channels, options = record['shape'], record['channels'], record['options']
    lower, upper = u32(-0.10011), u32(0.7001)
    records = [[mode, first, count, lower if mode == 3 else 0, upper if mode == 3 else 0, 3 if mode == 3 else 0]
               for mode, first, count in record['specs']]
    kind = (3 if options.get('prologue') else 2) if options.get('add') else 1 if options.get('narrow') else 0
    mask = (1 if options.get('tanh') else 0) | (2 if options.get('sigmoid') else 0) | (4 if options.get('clamp') else 0)
    p = np.zeros(2304, np.uint32)
    data = (ctypes.c_uint32 * (6 * len(records)))(*(v for r in records for v in r))
    rc = binder.window_exports_packet(p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), kind, mask, WP, HEIGHT, TOTAL,
                                      channels, data, len(records))
    assert rc == len(records), 'production packet writer rejected the stream'
    q = np.zeros(2304, np.uint32)
    narrow = shape[0] == 64
    for half in range(2):
        count = channels if narrow else max(0, min(64, channels - 64 * half))
        q[half * 1024 + 768:half * 1024 + 776] = [WP, IMAGE, TOTAL, u32(1.0), 0 if narrow and half else count, 0, 0, 0]
    encode_exports(packets, q, shape[:3] + [1] + shape[4:] if options.get('prologue') else shape, mask, records)
    assert np.array_equal(p, q), 'production packet differs from the fixture encoder'
    return p.view(np.uint8)


inputs = {}
for case in sorted({r['case'] for r in cases}):
    raw = next(r for r in cases if r['case'] == case)
    export = next(r for r in cases if r['case'] == case and r['variant'] == 'export')
    xs = {key: bf16(rng.uniform(-1, 1, n)) for key, n in raw['extents'].items() if key.startswith('x')}
    objects = export['extents']['b0'] // 1024
    w = weights(objects)
    if export['options'].get('prologue'):
        # Prologue objects (write_prologue_object): bf16 scales at 0 and fp32
        # shifts at 1024, 8 copies per 8-channel block, the grid header at 3072.
        for o in range(objects - 1):
            obj = np.zeros(9216, np.uint8)
            obj[:1024] = bf16(np.repeat(rng.uniform(0.5, 1.5, 64), 8).reshape(8, 8, 8).transpose(0, 2, 1).reshape(-1)).view(np.uint8)
            obj[1024:3072] = np.repeat(rng.uniform(-0.25, 0.25, 64), 8).reshape(8, 8, 8).transpose(0, 2, 1).reshape(-1).astype(np.float32).view(np.uint8)
            obj[3072:3104] = np.array([WP, IMAGE, TOTAL, int(bf16([1.0])[0]) << 16, 1, 0, 0, 0], np.int32).view(np.uint8)
            w[o * 9216:(o + 1) * 9216] = obj
    w[(objects - 1) * 9216:] = packet(export)  # the raw stream reads only the objects before it
    inputs[case] = (xs, w)

instr = allocate(max(np.fromfile(image_dir / (r['key'] + '.bin'), np.uint32).nbytes for r in cases), True)
marker = allocate(COMPLETION_BYTES)
results = {}
for record in cases:
    xs, w = inputs[record['case']]
    words = np.fromfile(image_dir / (record['key'] + '.bin'), np.uint32)
    buffers, targets = {}, np.zeros(20, np.uint64)
    for key, elements in record['extents'].items():
        name, region = key[:-1], int(key[-1])
        argument = ('x', 'b', 'c', 'xe', 's').index(name)
        size = elements * (9 if key[0] == 'b' else 2)
        buffers[key] = allocate(size + 4096)
        targets[4 * argument + region] = buffers[key].address()
    targets[4 * COMPLETION_ARGUMENT + 1] = marker.address()  # completion marker: S region 1 (program_catalogue STREAM_ABI)
    patched = words.copy()
    patches = binder.window_exports_relocate(patched.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(patched),
                                             marker.address(), targets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
    assert patches > 0, f"{record['key']}: relocation rejected"
    put(instr, patched)
    runs = []
    for replay in range(3):
        for key, bo in buffers.items():
            if key.startswith('x'):
                put(bo, xs[key])
            elif key == 'b0':
                put(bo, w[:record['extents']['b0'] * 9])
            else:
                put(bo, np.full((record['extents'][key] + 2048), GUARD, np.uint16))
        put(marker, np.full(COMPLETION_BYTES // 2, GUARD, np.uint16))
        state = kernel(3, instr, len(patched), marker, marker, marker, marker, marker).wait(10000)
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"{record['key']}: device state {state}")
        # C tiles, and S (a statistics stream's per-core channel sums).
        outputs = {key: get(bo, (record['extents'][key] + 2048) * 2) for key, bo in buffers.items() if key[0] in 'cs'}
        for key, source in xs.items():
            assert np.array_equal(get(buffers[key], source.nbytes), source), 'input mutated'
        assert np.array_equal(get(buffers['b0'], record['extents']['b0'] * 9, np.uint8), w[:record['extents']['b0'] * 9]), \
            'parameters mutated'
        for key, value in outputs.items():
            assert np.all(value[record['extents'][key]:] == GUARD), f'{key} guard past the output overwritten'
        runs.append(outputs)
    for later in runs[1:]:
        assert all(np.array_equal(runs[0][k], later[k]) for k in runs[0]), 'replays differ'
    results[f"{record['case']}_{record['variant']}"] = runs[0]
    print(json.dumps({'case': record['case'], 'variant': record['variant'], 'key': record['key'], 'patches': patches,
                      'replays': 3, 'workers': 32}), flush=True)

for case, (xs, w) in inputs.items():
    arrays = {f'x_{k}': v for k, v in xs.items()}
    for variant in ('raw', 'export', 'stats'):
        for key, value in results.get(f'{case}_{variant}', {}).items():
            arrays[f'{variant}_{key}'] = value
    np.savez(out / f'{case}.npz', **arrays)
print('WINDOW EXPORT STREAMS RAN', len(cases), 'streams', flush=True)
