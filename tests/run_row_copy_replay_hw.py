#!/usr/bin/env python3
"""Exact word and guard check for two-size resident row-copy receipts."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyxrt

from generic_streams import STREAM_ABI
from row_copy import RowCopy


def check(device, directory, key, copy, stem, output):
    spec = RowCopy(copy)
    source_bytes, target_bytes, _ = spec.parts
    image = pyxrt.xclbin(str(directory / 'program.xclbin'))
    device.register_xclbin(image)
    ctx = pyxrt.hw_context(device, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    to = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    from_ = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def upload(group, data, size=None):
        flags = pyxrt.bo.cacheable if group == 1 else pyxrt.bo.host_only
        bo = pyxrt.bo(device, max(4096, data.nbytes, size or 0), flags, kernel.group_id(group))
        bo.write(data.tobytes(), 0)
        bo.sync(to)
        return bo

    words = np.fromfile(directory / (key + '.bin'), np.uint32)
    instr = upload(1, words)
    data = np.arange(source_bytes//4, dtype=np.uint32) ^ np.uint32(0xABAB0000)
    fill = np.full(target_bytes//4 + 16, 0xdeadbeef, np.uint32)
    expect = fill.copy()
    for a, b, axes in spec.patterns():
        starts = np.indices(tuple(c for c, _, _ in axes), sparse=True)
        source_at = a//4 + sum(i*(s//4) for i, (_, s, _) in zip(starts, axes, strict=True))
        target_at = b//4 + sum(i*(d//4) for i, (_, _, d) in zip(starts, axes, strict=True))
        expect[target_at] = data[source_at]
    source, unused, target = upload(3, data), upload(4, np.zeros(1, np.uint32)), upload(5, fill)
    scratch = upload(6, np.zeros(1, np.uint32))
    abi = STREAM_ABI['completion']
    marker = pyxrt.bo(device, abi['region_bytes'] + abi['bytes'], pyxrt.bo.host_only,
                      kernel.group_id(3+abi['argument']))
    start = time.perf_counter_ns()
    state = kernel(3,instr,len(words),source,unused,target,scratch,marker).wait(10000)
    ms = (time.perf_counter_ns()-start)/1e6
    assert state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, state
    target.sync(from_)
    got = np.frombuffer(target.read(fill.nbytes,0), np.uint32).copy()
    np.savez(output / (stem + '.npz'), source=data, output=got, expected=expect,
             dispatch_ms=ms, instruction_words=len(words))
    np.testing.assert_array_equal(got,expect)
    print(stem, len(words), 'words', round(ms, 3), 'ms, exact', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    device = pyxrt.device(0)
    for line in args.receipts.read_text().splitlines():
        path, receipt = line.split(' ',1)
        result = json.loads(receipt)
        recipe = args.receipts.parent / path
        check(device,Path(result['directory']),result['key'],recipe.read_text().strip(),recipe.stem,args.output)


if __name__ == '__main__':
    main()
