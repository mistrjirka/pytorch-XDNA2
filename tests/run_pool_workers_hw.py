#!/usr/bin/env python3
"""Run saved zoo pool geometries with exact patterned inputs and full dumps."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyxrt

from generic_streams import STREAM_ABI
from max_pool_stripe import StripeStream


def run(directory, spec, output):
    directory = Path(directory)
    B, C, H, W, OH, OW, KH, KW, SY, SX, PY, PX, DY, DX, mode = spec.fields[:15]
    backward = bool(mode & 1)
    device = pyxrt.device(0)
    image = pyxrt.xclbin(str(directory / 'program.xclbin'))
    device.register_xclbin(image)
    context = pyxrt.hw_context(device, image.get_uuid())
    kernel = pyxrt.kernel(context, 'MLIR_AIE')
    to = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    from_ = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def bo(group, size):
        flags = pyxrt.bo.cacheable if group == 1 else pyxrt.bo.host_only
        return pyxrt.bo(device, max(4096, size), flags, kernel.group_id(group))

    def tensor(group, extent, shape, layout, dtype, guard):
        dtype = np.dtype(dtype)
        base, pitch, pixel, plane = layout
        channels_per_plane = pixel // dtype.itemsize
        port = bo(group, extent + 4096)
        data = np.frombuffer(port.map(), np.uint8, extent + 4096)
        data.view(dtype).fill(guard)
        offsets = (base + np.arange(B)[:, None, None, None] * (shape[0] + 2) * pitch
                   + np.arange(shape[0])[None, :, None, None] * pitch
                   + np.arange(shape[1])[None, None, :, None] * pixel
                   + (np.arange(C) // channels_per_plane)[None, None, None, :] * plane
                   + (np.arange(C) % channels_per_plane)[None, None, None, :] * dtype.itemsize)
        return port, data.view(dtype), offsets // dtype.itemsize

    extents = spec.extents
    a, source, a_at = tensor(3, extents[0], (OH, OW) if backward else (H, W), spec.fields[15:19], np.uint16, 0x7fc0)
    i, ids, i_at = tensor(4, extents[1], (OH, OW), spec.fields[19:23], np.int64, -1)
    v, values, v_at = tensor(5, extents[2], (H, W) if backward else (OH, OW), spec.fields[23:27], np.uint16, 0xA5A5)
    scratch = bo(6, spec.coefficient_bytes * max(1, spec.coefficient_banks))
    if spec.coefficient_width:
        assert spec.coefficient_banks == 1, 'fixture input has one bank'
        for half in range(spec.coefficient_bytes // 4096):
            scratch.write(np.full(512, 0x3f80, np.uint16).tobytes(), half * 4096)
            scratch.write(bytes(2048), half * 4096 + 1024)
        scratch.sync(to)
    completion = STREAM_ABI['completion']
    marker = bo(3 + completion['argument'], completion['region_bytes'] + completion['bytes'])
    words = np.fromfile(directory / (spec.key + '.bin'), np.uint32)
    instr = bo(1, words.nbytes)
    instr.write(words.tobytes(), 0)
    instr.sync(to)
    expected_id = ids.copy()
    expected_out = values.copy()
    if backward:
        y, x = np.arange(OH) * SY, np.arange(OW) * SX
        index = y[:, None] * W + x
        payload = np.random.default_rng(20).integers(0x4000, 0x4100, a_at.shape, dtype=np.uint16)
        ids[i_at] = index[None, :, :, None]
        source[a_at] = payload
        expected_out[v_at] = 0
        expected_out[v_at[:, y[:, None], x, :]] = payload
        expected_id = ids.copy()
    else:
        payload = np.random.default_rng(21).permutation(H * W).reshape(H, W)
        payload = (0x3f00 + payload // 13).astype(np.uint16)
        # Distinguish sheets while preserving the same within-window ordering.
        offset = (np.arange(B, dtype=np.uint16)[:, None] * C + np.arange(C, dtype=np.uint16)[None, :])
        source[a_at] = payload[None, :, :, None] + offset[:, None, None, :]
        for y in range(OH):
            for x in range(OW):
                yy = [y * SY - PY + k * DY for k in range(KH)]
                xx = [x * SX - PX + k * DX for k in range(KW)]
                area = [(r, c) for r in yy for c in xx if 0 <= r < H and 0 <= c < W]
                r, c = max(area, key=lambda rc: payload[rc])
                expected_id[i_at[:, y, x, :]] = r * W + c
                expected_out[v_at[:, y, x, :]] = payload[r, c] + offset
    a.sync(to)
    times = []
    for step in range(3):
        v.sync(to)
        i.sync(to)
        start = time.perf_counter_ns()
        state = kernel(3, instr, len(words), a, i, v, scratch, marker).wait(8000)
        times.append((time.perf_counter_ns() - start) / 1e6)
        v.sync(from_)
        i.sync(from_)
        np.savez(output / (spec.key + f'-{step}.npz'), source=source, indices=ids, output=values,
                 expected_indices=expected_id, expected_output=expected_out, dispatch_ms=times[-1], words=len(words))
        assert state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, state
        np.testing.assert_array_equal(values, expected_out)
        np.testing.assert_array_equal(ids, expected_id)
    print(spec.key, 'bit-exact', len(words), 'words', times, flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    records = [json.loads(line) for line in (root / 'pool-compile.log').read_text().splitlines()]
    for arm in ('pool-dumps',) if len(sys.argv) == 2 else ('A1', 'B1', 'B2', 'A2'):
        destination = root / arm
        destination.mkdir(exist_ok=True)
        for receipt in records:
            key = receipt['key']
            directory = Path(receipt['directory'])
            if arm.startswith('A'):
                directory = (Path(sys.argv[2]) / (key + '.bin')).resolve(strict=True).parent
            print(arm, flush=True)
            run(directory, StripeStream(key.removeprefix('max_pool_stripe_')), destination)
