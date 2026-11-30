"""Isolate FC1 forward packing and measure the incremental pack_half cost."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path[:0] = [str(DESIGNS), str(DESIGNS.parents[1])]


def build(path, repeats):
    from unittest.mock import patch
    from aie.iron.controlflow import range_
    import adam_engine
    from dense_weight_pack import DensePack
    from program_catalogue import ProgramRequest
    from program_streams import create_program_stream
    from shared_engines import optimizer_engine
    from shared_program import build_program_stream

    def repeat_pack(inp, out, pack, fwd, dx, **kwargs):
        def controlled(state, result, mode):
            with_repeat = repeats > 1
            if with_repeat:
                for _ in range_(repeats):
                    pack(state, result, mode)
            else:
                pack(state, result, mode)
        return original(inp, out, controlled, fwd, dx, **kwargs)

    request = ProgramRequest.from_dict(dict(schema=1, target='npu2', profile='broadcast_split_one_hot_v1',
                                            engines=[{'engine': 'state'}]))
    options = dict(dense_pack_k=25088, dense_pack_o=4096, dense_pack_transpose=0, dense_pack_bias=1,
                   dense_pack_bias_format=2, dense_pack_bias_values=4096, dense_pack_panel=384)
    spec = DensePack(25088, 4096, 0, 1, 2, 4096, 384)
    stream = create_program_stream(request, 'adam', options)
    path.mkdir(parents=True, exist_ok=True)
    original = adam_engine.emit_pack
    with patch.object(adam_engine, 'emit_pack', repeat_pack):
        build_program_stream(path, (optimizer_engine(),), stream.argument_types, stream.emit, stream.key,
                             keep_prj=True, contract=request.stream_contract)
    (path/'case.json').write_text(json.dumps(dict(key=stream.key, repeats=repeats,
        extents=[4*spec.state_words, 4*spec.bias_words, 4*spec.output_words, 4],
        halves=2*spec.blocks*(spec.reductions+1))))


def run(path):
    import numpy as np
    import pyxrt
    from program_catalogue import STREAM_ABI

    case = json.loads((path/'case.json').read_text())
    code = (path/(case['key']+'.bin')).read_bytes()
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(path/'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def bo(group, size):
        flags = pyxrt.bo.cacheable if group == 1 else pyxrt.bo.host_only
        return pyxrt.bo(dev, max(size, 4096), flags, kernel.group_id(group))

    completion = STREAM_ABI['completion']
    sizes = case['extents'] + [completion['region_bytes']+completion['bytes']]
    assert completion['argument'] == 4
    args = [bo(3+i, n) for i, n in enumerate(sizes)]
    inst = bo(1, len(code)); inst.write(code, 0); inst.sync(todev)
    for arg, size in zip(args[:2], sizes):
        v = np.frombuffer(arg.map(), np.uint16, count=size//2).reshape(-1, 5120)
        v[:, 2048:3072] = (np.arange(1024, dtype=np.uint16)[None, :] % 256) + 0x3e80
        arg.sync(todev)
    raw = np.frombuffer(args[2].map(), np.uint8, count=sizes[2])
    times, hashes = [], set()
    for i in range(4):
        raw.fill(0)
        args[2].sync(todev)
        start = perf_counter_ns()
        status = kernel(3, inst, len(code)//4, *args).wait(10000)
        elapsed = perf_counter_ns()-start
        if status != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'pack probe returned {status}; do not retry')
        args[2].sync(fromdev)
        if not np.all(np.any(raw.reshape(-1,4608), axis=1)):
            raise AssertionError('not all packed halves were written')
        hashes.add(sha256(raw).hexdigest())
        if i:
            times.append(elapsed/1e6)
    assert len(hashes) == 1
    print(json.dumps(dict(case, samples_ms=times, median_ms=median(times), words=len(code)//4,
                          bo_bytes=sum(bo.size() for bo in args)+inst.size(), sha256=hashes.pop())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('action', choices=('build', 'run', '_worker'))
    parser.add_argument('--repeats', type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    if args.action == 'build':
        build(args.path.resolve(), args.repeats)
    elif args.action == '_worker':
        run(args.path.resolve())
    else:
        if 'NPU_DISPATCH_TIMEOUT_MS' in os.environ:
            parser.error('default watchdog required')
        from run_dma_bandwidth_hw import guarded
        # FC1 initializes and hashes ~1.4 GB of device mappings, then runs four dispatches.
        guarded(args.path.resolve(), budget='60s', command=[sys.executable, str(Path(__file__).resolve()),
                                                           str(args.path.resolve()), '_worker'])
