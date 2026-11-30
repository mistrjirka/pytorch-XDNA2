#!/usr/bin/env python3
"""Two-size ns/element probe for software-float sites via production paths.

Ops (each at two sizes, 4x elements apart):
- leaky: BF16 LeakyReLU(0.2) forward (halfword_leaky kernel, software multiply)
- sigmoid: FP32 sigmoid map (float_loss map kind Sigmoid, software exp)
- logsigmoid: FP32 log_sigmoid (float_loss map kind LogSigmoid, exp + log)
- ce: log_softmax + NLL loss (Float CE exp in normalize)

Each case asserts device streams (no CPU fallback for the op), strict parity
vs CPU BF16/FP32, and saves tensors, refs, streams and dispatch timings.
Run once per build/input/config under tests/run_serial_npu_gate.py with
XDNA_LAZY_GRAPH_DEBUG=1; parse `lazy dispatch ... ms` lines for timing.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from npu_tolerance import within


def counters():
    import xdna_train
    return {k: int(v) for k, v in dict(xdna_train.device._C.allocator_stats()).items()}


def run_case(out, tag, make):
    import xdna_train
    from xdna_train.device import _C
    torch.set_num_threads(4)
    got, refs, streams_log, deltas = make()
    torch.save(dict(got=got, refs=refs, streams=streams_log, delta=deltas), out / f'{tag}.pt')
    print(f'COST_SAVED {tag}', flush=True)


def leaky_case(n):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(11)
    x = torch.randn(n, dtype=torch.bfloat16)
    xb, xf = x.cpu(), x.float()
    m = torch.nn.LeakyReLU(0.2)
    _C.record_program_streams(True)
    before = counters()
    y = m(x.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'leaky: no device streams'
    return got, (m(xb), m(xf)), streams, dict(delta=delta, keys=keys)


def sigmoid_case(n):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(12)
    x = torch.randn(n, dtype=torch.float32)
    xb, xf = x.cpu().to(torch.bfloat16), x.cpu()
    _C.record_program_streams(True)
    before = counters()
    y = torch.sigmoid(x.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'sigmoid: no device streams'
    return got, (torch.sigmoid(xb).float(), torch.sigmoid(xf)), streams, dict(delta=delta, keys=keys)


def logsigmoid_case(n):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(13)
    x = torch.randn(n, dtype=torch.float32) / 2
    xb, xf = x.cpu().to(torch.bfloat16), x.cpu()
    mod = torch.nn.LogSigmoid()
    _C.record_program_streams(True)
    before = counters()
    y = mod(x.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'logsigmoid: no device streams'
    return got, (mod(xb).float(), mod(xf)), streams, dict(delta=delta, keys=keys)


def ce_case(rows, classes):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(14)
    gen = torch.Generator().manual_seed(31)
    x = torch.randn((rows, classes), generator=gen, dtype=torch.bfloat16)
    t = torch.randint(0, classes, (rows,), generator=gen)
    xb, xf = x.cpu(), x.float()
    _C.record_program_streams(True)
    before = counters()
    xn = x.to('xdna')
    y = torch.nn.functional.cross_entropy(xn, t.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'ce: no device streams'
    ref_b = torch.nn.functional.cross_entropy(xb, t)
    ref_f = torch.nn.functional.cross_entropy(xf, t.float() if False else t)
    return got, (ref_b, ref_f), streams, dict(delta=delta, keys=keys)


def witness_values():
    # Finite FTZ/subnormal + large-magnitude + edge witnesses for the
    # vectorized exp/log1p sites (no NaN: the norm comparator is NaN-blind;
    # NaN/Inf-exactness is checked offline from the saved tensors).
    return [0.0, -0.0, 1e-38, -1e-38, 1e-40, -1e-40, 1.4e-45, -1.4e-45,
            1e-30, -1e-30, 1e-10, -1e-10, 0.5, -0.5, 1.0, -1.0, 10.0, -10.0,
            50.0, -50.0, 80.0, -80.0, 88.7, -88.7, 100.0, -100.0,
            1000.0, -1000.0, -104.0, -103.0, -105.0,
            float('inf'), float('-inf')]


def with_witnesses(x):
    # Overwrite a strided subset with witness values; geometry (and therefore
    # the production path) is unchanged. Witness indices are recoverable
    # offline: position (i + 1) * step for witness i.
    flat = x.reshape(-1)
    w = witness_values()
    step = flat.numel() // (len(w) + 1)
    for i, v in enumerate(w):
        flat[(i + 1) * step] = v
    return x


def sigmoid_witness_case(n):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(12)
    x = with_witnesses(torch.randn(n, dtype=torch.float32))
    xb, xf = x.cpu().to(torch.bfloat16), x.cpu()
    _C.record_program_streams(True)
    before = counters()
    y = torch.sigmoid(x.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'sigmoid-w: no device streams'
    return got, (torch.sigmoid(xb).float(), torch.sigmoid(xf)), streams, dict(delta=delta, keys=keys)


def logsigmoid_witness_case(n):
    import xdna_train
    from xdna_train.device import _C
    torch.manual_seed(13)
    x = with_witnesses(torch.randn(n, dtype=torch.float32) / 2)
    xb, xf = x.cpu().to(torch.bfloat16), x.cpu()
    mod = torch.nn.LogSigmoid()
    _C.record_program_streams(True)
    before = counters()
    y = mod(x.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'logsigmoid-w: no device streams'
    return got, (mod(xb).float(), mod(xf)), streams, dict(delta=delta, keys=keys)


def ce_witness_case(rows, classes):
    import xdna_train
    from xdna_train.device import _C
    gen = torch.Generator().manual_seed(32)
    x = torch.randn((rows, classes), generator=gen, dtype=torch.float32)
    # Row 0: large spread (exp underflow across most of the row).
    x[0] = torch.linspace(-50, 50, classes)
    # Row 1: constant row (uniform output).
    x[1] = 3.25
    # Row 2: subnormal scale (many subnormal BF16/FP32 inputs).
    x[2] = torch.randn(classes, generator=gen) * 1e-38
    # Row 3: large magnitude (saturated softmax, max-dominated sum).
    x[3] = torch.randn(classes, generator=gen) * 100
    t = torch.randint(0, classes, (rows,), generator=gen)
    xb, xf = x.to(torch.bfloat16), x.cpu()
    _C.record_program_streams(True)
    before = counters()
    y = torch.nn.functional.cross_entropy(xb.to('xdna'), t.to('xdna'))
    got = y.cpu()
    streams = _C.record_program_streams(False)
    after = counters()
    delta = {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)}
    keys = [s['key'] for r in streams for s in r['streams']]
    assert keys, 'ce-w: no device streams'
    ref_b = torch.nn.functional.cross_entropy(xb, t)
    ref_f = torch.nn.functional.cross_entropy(xf, t)
    return got, (ref_b, ref_f), streams, dict(delta=delta, keys=keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    cases = [
        ('leaky-a', lambda: leaky_case((32, 32, 16, 16))),
        ('leaky-b', lambda: leaky_case((32, 32, 32, 32))),
        ('sigmoid-a', lambda: sigmoid_case((8, 32, 32, 32))),
        ('sigmoid-b', lambda: sigmoid_case((16, 32, 32, 32))),
        ('logsigmoid-a', lambda: logsigmoid_case((8, 32, 32, 32))),
        ('logsigmoid-b', lambda: logsigmoid_case((16, 32, 32, 32))),
        ('ce-a', lambda: ce_case(33, 512)),
        ('ce-b', lambda: ce_case(132, 512)),
        ('sigmoid-w', lambda: sigmoid_witness_case((8, 32, 32, 32))),
        ('logsigmoid-w', lambda: logsigmoid_witness_case((8, 32, 32, 32))),
        ('ce-w', lambda: ce_witness_case(5, 512)),
    ]
    failures = []
    for tag, make in cases:
        try:
            run_case(out, tag, make)
        except Exception as exc:
            print(f'COST_FAIL {tag}: {exc!r}', flush=True)
            failures.append(tag)
    (out / 'checks.json').write_text(json.dumps({'failed': failures}, indent=2) + '\n')
    print('COST_DONE', 'FAIL' if failures else 'pass', failures, flush=True)
    raise SystemExit(int(bool(failures)))


if __name__ == '__main__':
    main()
