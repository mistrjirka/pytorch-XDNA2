#!/usr/bin/env python3
"""Exercise framed Float transport with a distinct exact result at every frame."""
import argparse
from pathlib import Path
import time

import numpy as np
import pyxrt

from generic_streams import STREAM_ABI


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('key')
    p.add_argument('output', type=Path)
    p.add_argument('--guard-unused', action='store_true')
    args = p.parse_args()
    mode = 0 if args.key.startswith('float_loss_') else 8
    expected_frames = int(args.key.rsplit('_n', 1)[1])
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(args.image / 'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    to = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    from_ = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def upload(group, data, instructions=False):
        flags = pyxrt.bo.cacheable if instructions else pyxrt.bo.host_only
        bo = pyxrt.bo(dev, max(4096, data.nbytes), flags, kernel.group_id(group))
        bo.write(data.tobytes(), 0)
        bo.sync(to)
        return bo

    n = expected_frames
    frames = np.zeros((n, 1024), dtype=np.uint32)
    frames[:, 0] = mode
    frames[:, 1] = 128
    if mode == 0:
        payload = 0x3F00 + np.arange(n * 128, dtype=np.uint32).reshape(n, 128) % 1021
        frames[:, 64:128] = payload[:, ::2] | (payload[:, 1::2] << 16)
        expect = payload << 16
    else:
        values = np.arange(n * 128, dtype=np.float32).reshape(n, 128)
        frames[:, 64:192] = values.view(np.uint32)
        frames[:, 192:320] = np.float32(37).view(np.uint32)
        expect = (values - np.float32(37)).view(np.uint32)
    guard = np.uint32(0xBAD01234)
    out = np.full_like(frames, guard)
    words = np.fromfile(args.image / (args.key + '.bin'), np.uint32)
    instruction = upload(1, words, True)
    src, unused, target, scratch = [upload(i, a) for i, a in enumerate(
        (frames, np.zeros(1, np.uint32), out, np.zeros(1, np.uint32)), 3)]
    completion = STREAM_ABI['completion']
    marker = pyxrt.bo(dev, completion['region_bytes'] + completion['bytes'],
                      pyxrt.bo.host_only, kernel.group_id(3 + completion['argument']))
    durations = []
    for step in range(3):
        before = time.perf_counter_ns()
        state = kernel(3, instruction, len(words), src, unused, target, scratch, marker).wait(10000)
        durations.append((time.perf_counter_ns() - before) / 1e6)
        target.sync(from_)
        got = np.frombuffer(target.read(out.nbytes, 0), np.uint32).copy().reshape(out.shape)
        np.savez(args.output / f'{args.key}-{step}.npz', frames=frames, output=got, expected=expect,
                 dispatch_ms=durations[-1], instruction_words=len(words))
        assert state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, state
        np.testing.assert_array_equal(got[:, :128], expect)
        if args.guard_unused:
            assert (got[:, 256:] == guard).all(), 'changed unowned quarters of output slot'
    print(args.key, 'bit-exact', len(words), 'words, dispatch ms', durations, flush=True)


if __name__ == '__main__':
    main()
