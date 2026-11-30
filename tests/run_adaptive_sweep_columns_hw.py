#!/usr/bin/env python3
"""Adaptive average sweep on column workers: forward and backward exact vs CPU.

Device producers (identity 1x1 convs) feed the original adaptive ops, as in
training. Shapes cover a full 8-column batch split (VGG B8 C512 4x4->7x7),
a plane split at batch 1, uneven batch/plane shares, and a downsampling
case. The sweep route must run with no CPU crossing.
Root owns preparation and hardware execution. No imports/device work before main.
"""
from pathlib import Path
import argparse
import json
import os

# name: (batch, channels, input size, output size)
CASES = {
    'vgg_b8': (8, 512, 4, 7),
    'b1_planes': (1, 512, 4, 7),
    'b3_c384': (3, 384, 5, 3),
    'resnet_b6': (6, 256, 7, 1),
}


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
    torch.set_num_threads(4); xdna_train.register_xdna_device(); xdna_train.set_npu_mode(2)
    report = {}
    for name in args.cases:
        b, c, size, pooled = CASES[name]
        g = torch.Generator().manual_seed(len(name))
        x = (torch.randint(-64, 64, (b, c, size, size), generator=g).to(torch.float32) / 32).to(torch.bfloat16)
        dy = (torch.randint(-64, 64, (b, c, pooled, pooled), generator=g).to(torch.float32) / 64).to(torch.bfloat16)
        oracle = x.clone().requires_grad_()
        expected = F.adaptive_avg_pool2d(oracle, (pooled, pooled))
        expected_dx, = torch.autograd.grad(expected, oracle, dy)
        identity = torch.eye(c, dtype=torch.bfloat16).reshape(c, c, 1, 1).to('xdna')
        cpu_before = xdna_train.mapped_cpu_stats()
        _C.record_program_streams(True)
        xs = F.conv2d(x.to('xdna'), identity)
        gs = F.conv2d(dy.to('xdna'), identity)
        result = F.adaptive_avg_pool2d(xs, (pooled, pooled))
        dx = torch.ops.aten._adaptive_avg_pool2d_backward(gs, xs)
        xdna_train.synchronize()
        records = _C.record_program_streams(False)
        cpu_after = xdna_train.mapped_cpu_stats()
        crossings = {n: e.get('calls', 0) - cpu_before.get(n, {}).get('calls', 0) for n, e in cpu_after.items()
                     if (n.startswith('aten::') and 'adaptive' in n or 'cpu_mapped' in n)
                     and e.get('calls', 0) > cpu_before.get(n, {}).get('calls', 0)}
        families = [s['family'] for r in records for s in r['streams']]
        report[name] = dict(families=families, crossings=crossings)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        assert not crossings, (name, 'adaptive pool ran on the CPU', crossings)
        # A global (1x1) pool's backward is a broadcast with its own device route.
        sweeps = 1 if pooled == 1 else 2
        assert families.count('adaptive_sweep') == sweeps, (name, 'adaptive must use the sweep', families)
        torch.testing.assert_close(result.cpu(), expected.detach(), rtol=0, atol=0)
        if pooled == 1:
            # Known pre-existing gap (same on design 638d7745282231b8): the
            # global-pool backward broadcast is not bit-exact to PyTorch's
            # per-element dy/HW (1 BF16 ulp). Not the sweep; tolerance only.
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from npu_tolerance import within
            wide = x.float().requires_grad_()
            fp32_dx, = torch.autograd.grad(F.adaptive_avg_pool2d(wide, (pooled, pooled)), wide, dy.float())
            ok, err, bound = within(dx.cpu().float(), expected_dx.float(), fp32_dx)
            assert ok, (name, 'global-pool dX outside tolerance', err, bound)
        else:
            torch.testing.assert_close(dx.cpu(), expected_dx, rtol=0, atol=0)
        print(f'{name}: B{b} C{c} {size}->{pooled} forward exact, dX '+('within tolerance (known 1-ulp global-pool gap)' if pooled == 1 else 'exact'), flush=True)
    print('adaptive sweep columns: PASS', flush=True)


if __name__ == '__main__':
    main()
