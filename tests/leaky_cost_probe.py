#!/usr/bin/env python3
"""Two-size ns/element probe for the halfword leaky kernel (exact multiply).

The kernel never runs standalone in production (no 'l,' keys in any saved
gate) and standalone LeakyReLU falls back to CPU, so this drives the affine
word path directly: an 'a,' control (plain copy) plus an 'l,' test (same
geometry with slope) at two sizes. Each saves tensors, refs, streams and
dispatch timings; parity is checked offline from the saved files.
"""
import argparse
import json
from pathlib import Path
import sys
import time

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path[:0] = [str(DESIGNS), str(DESIGNS.parents[1])]


def spec_for(slope, batches):
    body = (f'{batches * 108},{batches * 108},{batches * 96},0,4,0,'
            f'{batches},216,216,96,2,100,100,48,3,32,32,16,4,1,1,4,4,8,8,1')
    return ('l,%d,' % slope + body) if slope else ('a,' + body)


def build(path, name, descriptor):
    from program_catalogue import IMAGE_ENGINES, ProgramRequest
    import shared_engines
    from program_streams import create_program_stream
    from shared_program import build_program_stream
    request = ProgramRequest.from_dict(dict(schema=1, target='npu2', profile='broadcast_split_one_hot_v1',
                                            engines=[{'engine': 'halfword_copy'}]))
    stream = create_program_stream(request, 'halfword_copy', {'halfword_copy': descriptor})
    engines = (getattr(shared_engines, IMAGE_ENGINES['halfword_copy'].adapter)(),)
    build_program_stream(path, engines, stream.argument_types, stream.emit, stream.key,
                         keep_prj=True, contract=request.stream_contract)
    from program_catalogue import STREAM_ABI
    (path / 'case.json').write_text(json.dumps(dict(name=name, descriptor=descriptor, key=stream.key,
                                                    marker=STREAM_ABI['completion'])))
    return stream.key


def walk_entries(descriptor):
    from affine_word_copy import AffineWords
    from itertools import product
    spec = AffineWords(**{'halfword_copy': descriptor})
    entries = []
    for lanes, bases, shape in spec.boxes():
        for point in product(*(range(n) for n, *_ in shape)):
            a, b, c = (base + sum(x * axis[i + 1] for x, axis in zip(point, shape))
                        for i, base in enumerate(bases))
            entries.append((c, (-1 if lanes[0] < 0 else 2 * a + lanes[0],
                                -1 if lanes[1] < 0 else 2 * b + lanes[1])))
    return entries


def run(path, name, descriptor):
    import numpy as np
    import pyxrt
    case = json.loads((path / 'case.json').read_text())
    code = (path / (case['key'] + '.bin')).read_bytes()
    entries = walk_entries(descriptor)
    words = [c for c, _ in entries]
    # BO sizes: spec sizes are 32-bit words; cover walked extents with margin.
    src_words = max([l // 2 for _, lanes in entries for l in lanes if l >= 0]) + 2
    dst_words = max(words) + 2
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(path / 'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def alloc(group, n):
        bo = pyxrt.bo(dev, max(n, 4096), pyxrt.bo.host_only if group >= 3 else pyxrt.bo.cacheable,
                       kernel.group_id(group))
        assert bo.size() >= n
        return bo
    inst = alloc(1, len(code))
    inst.write(code, 0)
    inst.sync(todev)
    src = alloc(3, src_words * 4 + 4096)
    other = alloc(4, src_words * 4 + 4096)
    dst = alloc(5, dst_words * 4 + 4096)
    scratch = alloc(6, 4096)
    marker = case['marker']
    comp = alloc(3 + marker['argument'], marker['region_bytes'] + marker['bytes'])
    rng = np.random.default_rng(465)
    # Patterned BF16 with negatives (leaky changes them); distinct lanes.
    vals = (rng.integers(0, 65536, src_words * 2).astype(np.uint16))
    vals[::3] = 0x3e4c  # +0.1992
    vals[1::3] = 0xbe4c  # -0.1992
    src_np = np.frombuffer(src.map(), np.uint16, src_words * 2 + 2048)
    other_np = np.frombuffer(other.map(), np.uint16, src_words * 2 + 2048)
    dst_np = np.frombuffer(dst.map(), np.uint16, dst_words * 2 + 2048)
    src_np[:src_words * 2] = vals[:src_words * 2]
    other_np[:src_words * 2] = vals[:src_words * 2] ^ 0x8000
    src.sync(todev)
    other.sync(todev)
    samples = []
    for tick in range(6):
        dst_np[:] = 0x7667
        dst.sync(todev)
        start = time.perf_counter()
        state = kernel(3, inst, len(code) // 4, src, other, dst, scratch, comp).wait(5000)
        elapsed = time.perf_counter() - start
        assert state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, state
        dst.sync(fromdev)
        if tick:
            samples.append(elapsed)
    import statistics
    result = dict(name=name, key=case['key'], descriptor=descriptor,
                  src_words=src_words, dst_words=dst_words,
                  walked_words=len(entries),
                  ms_min=min(s * 1e3 for s in samples),
                  ms_median=statistics.median(s * 1e3 for s in samples),
                  dst_u16=dst_np[:dst_words * 2].copy(),
                  src_u16=src_np[:src_words * 2].copy(),
                  other_u16=other_np[:src_words * 2].copy())
    import pickle
    with open(path / 'result.pkl', 'wb') as f:
        pickle.dump(result, f)
    print('LEAKY_RUN', name, 'median_ms=%.3f' % result['ms_median'],
          'words=%d' % len(entries), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('action', choices=('build', 'run'))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    # bf16(0.2) << 16
    slope = int(np.float32(0.2).view(np.uint32) >> 16) << 16
    print('slope bits:', hex(slope), flush=True)
    names = (('copy-a', 2), ('copy-b', 8), ('leaky-a', 2), ('leaky-b', 8))
    if args.action == 'build':
        keys = {}
        for name, batches in names:
            descriptor = spec_for(None if name.startswith('copy') else slope, batches)
            path = out / name
            path.mkdir(parents=True, exist_ok=True)
            keys[name] = build(path, name, descriptor)
            print('LEAKY_BUILT', name, keys[name], flush=True)
        (out / 'keys.json').write_text(json.dumps(keys, indent=2) + '\n')
        print('LEAKY_DONE', flush=True)
        return
    for name, batches in names:
        descriptor = spec_for(None if name.startswith('copy') else slope, batches)
        run(out / name, name, descriptor)
    print('LEAKY_RUN_DONE', flush=True)


if __name__ == '__main__':
    main()
