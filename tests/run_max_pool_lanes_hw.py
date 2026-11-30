#!/usr/bin/env python3
"""Max-pool stripe: column workers and lane-vector kernels against CPU, bit-exact.

Covers each kernel path (8-lane pixel pairs, 16-lane vectors, scalar lanes),
odd output widths (pair tail), partial channel slabs, batch partitions,
overlapping windows (repeated contributions), and adversarial values:
ties, signed zeros, -inf and NaN in the input and in dY. Values and indices
must equal CPU bit for bit (NaN payload aside: both must be NaN); dX must be
exact. The pool must stay on the stripe route with no CPU fallback.
Root owns preparation and hardware execution. No imports/device work before main.
"""
from pathlib import Path
import argparse
import json
import os
import time

# name: (batch, channels, height, width, kernel, stride, padding)
CASES = {
    'pair8': (3, 70, 16, 128, 2, 2, 0),       # lanes 8, partial slab, B3 workers
    'pair8_odd': (1, 16, 6, 130, 2, 2, 0),    # lanes 8, ow=65: lone pair tail
    'vec16': (8, 64, 32, 32, 2, 2, 0),        # lanes 32
    'overlap': (4, 48, 17, 32, 3, 2, 1),      # overlapping windows, padding
    'scalar4': (2, 8, 4, 256, 2, 2, 0),       # lanes 4: scalar path
    'vgg1': (8, 64, 128, 128, 2, 2, 0),       # VGG pool 1 timing shape
}


def adversarial(shape, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    # Few distinct levels force many exact ties inside windows.
    x = (torch.randint(-3, 4, shape, generator=g).to(torch.float32) / 4).to(torch.bfloat16)
    bits = x.view(torch.int16)
    pick = torch.rand(shape, generator=g)
    bits[pick < .04] = 0                      # +0
    bits[(pick >= .04) & (pick < .08)] = -32768  # -0
    bits[(pick >= .08) & (pick < .10)] = -128    # -inf (0xff80)
    bits[(pick >= .10) & (pick < .105)] = 0x7fc0  # NaN
    bits[(pick >= .105) & (pick < .107)] = -64    # negative NaN (0xffc0)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='*', default=list(CASES))
    args = parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    import torch.nn.functional as F
    import xdna_train
    from xdna_train.device import _C
    torch.set_num_threads(4); xdna_train.set_npu_mode(2)
    report = {}

    def same(actual, expected, what):
        a, e = actual.cpu(), expected
        an, en = torch.isnan(a.float()), torch.isnan(e.float())
        assert torch.equal(an, en), (what, 'NaN positions differ', int((an ^ en).sum()))
        diff = (a.view(torch.int16) != e.view(torch.int16)) & ~an
        assert not diff.any(), (what, int(diff.sum()), 'bit mismatches; first', diff.nonzero()[:4].tolist())

    for name in args.cases:
        b, c, h, w, k, s, p = CASES[name]
        x = adversarial((b, c, h, w), 1)
        if name == 'vgg1':
            x = torch.randn(b, c, h, w).to(torch.bfloat16)
        ev, ei = F.max_pool2d(x, k, s, p, return_indices=True)
        dy = adversarial(tuple(ev.shape), 2)
        dy[dy.isnan()] = 0.5  # NaN dY would also poison CPU's other adds; test separately below
        if name == 'overlap':
            dy = (torch.randn(ev.shape) * 3).to(torch.bfloat16)
        edx = torch.ops.aten.max_pool2d_with_indices_backward(dy, x, [k, k], [s, s], [p, p], [1, 1], False, ei)
        xd, dyd = x.to('xdna'), dy.to('xdna')
        cpu_before = xdna_train.mapped_cpu_stats()
        _C.record_program_streams(True)
        timings = []
        for repeat in range(3 if name == 'vgg1' else 1):
            start = time.perf_counter()
            v, i = F.max_pool2d(xd, k, s, p, return_indices=True)
            # Training dY always has a device producer (row raster); an exact
            # unit multiply keeps every bit pattern except NaN payloads.
            dx = torch.ops.aten.max_pool2d_with_indices_backward(dyd * 1, xd, [k, k], [s, s], [p, p], [1, 1], False, i)
            xdna_train.synchronize()
            timings.append(time.perf_counter() - start)
        records = _C.record_program_streams(False)
        cpu_after = xdna_train.mapped_cpu_stats()
        fallbacks = {n: e.get('calls', 0) - cpu_before.get(n, {}).get('calls', 0) for n, e in cpu_after.items()
                     if 'max_pool' in n and e.get('calls', 0) > cpu_before.get(n, {}).get('calls', 0)}
        stripes = [st['key'] for r in records for st in r['streams'] if st['family'] == 'max_pool_stripe']
        report[name] = dict(shape=[b, c, h, w, k, s, p], seconds=timings, stripes=stripes, fallbacks=fallbacks)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        assert not fallbacks, (name, 'max-pool ran on the CPU', fallbacks)
        modes = sorted(int(k.rsplit(':',1)[-1].split('x')[14]) & 1 for k in stripes)
        assert 0 in modes and 1 in modes, (name, 'forward and backward must both use the stripe', stripes)
        same(v, ev, f'{name} values')
        assert torch.equal(i.cpu(), ei), (name, 'indices differ', int((i.cpu() != ei).sum()))
        same(dx, edx, f'{name} dX')
        print(f'{name}: B{b} C{c} {h}x{w} k{k}s{s}p{p} exact; stripes {len(stripes)}; '
              f'seconds {[round(t, 4) for t in timings]}', flush=True)
    # NaN dY: the first contribution canonicalizes to the quiet NaN on device;
    # CPU keeps the payload. Both must be NaN at exactly the same positions.
    x = adversarial((2, 16, 8, 128), 3)
    ev, ei = F.max_pool2d(x, 2, 2, return_indices=True)
    dy = adversarial(tuple(ev.shape), 4)
    edx = torch.ops.aten.max_pool2d_with_indices_backward(dy, x, [2, 2], [2, 2], [0, 0], [1, 1], False, ei)
    v, i = F.max_pool2d(x.to('xdna'), 2, 2, return_indices=True)
    dx = torch.ops.aten.max_pool2d_with_indices_backward(dy.to('xdna') * 1, x.to('xdna'), [2, 2], [2, 2], [0, 0], [1, 1], False, i)
    same(dx, edx, 'NaN dY')
    print('max-pool lanes: all cases bit-exact PASS', flush=True)


if __name__ == '__main__':
    main()
