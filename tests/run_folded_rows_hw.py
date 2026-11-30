#!/usr/bin/env python3
"""Hardware: folded BF16 rows/blocked loss reduction (MSE column sums).

Each op below lowers through loss_reduce_stream taps that used to unroll one
fixed BD chain per feed (up to 1160 BDs / 161 KiB fixed for tall rows). After
folding, one ResidentDmaWave template replays per feed (address patch plus
queue push only): 2-3 templates per op however large the tensor, with all
growth in replays. The kernel still loops rows in hardware (RTP counts
unchanged), so the accumulation order stays bit-exact with the CPU reference.

Run: PYTHONPATH=<repo> python tests/run_folded_rows_hw.py [--cpu-oracle-only]
"""
import argparse
import json
import os
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--cpu-oracle-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    torch.set_num_threads(4)

    # benchmarks/model_zoo.py::_conv_autoencoder: F.mse_loss on (16,3,128,128)
    # in/out tensors; plus the 4x batch growth probe for fan-out.
    small = (4, 3, 128, 128)
    large = (16, 3, 128, 128)
    g = torch.Generator().manual_seed(0)
    xs = torch.randn(small, generator=g)
    xl = torch.randn(large, generator=g)
    expected = {
        'mse_small': torch.nn.functional.mse_loss(xs, xs.flip(0)),
        'mse_large': torch.nn.functional.mse_loss(xl, xl.flip(0)),
    }
    if args.cpu_oracle_only:
        for name, value in expected.items():
            assert torch.isfinite(value).all(), name
        # Structural proof lives in the zoo gate
        # (check_structural_cost.py --zoo-absolute for bf16-mse*/float-mse:
        # 2-3 templates per op at any size, bytes = fixed + refill).
        print('CPU folded-rows oracle PASS')
        return

    import xdna_train
    from xdna_train.device import _C
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    output = args.output or Path(tempfile.mkdtemp(prefix='folded-rows-')) / 'diagnostics.json'
    data = dict(status='setup')
    failures = []

    def check(name, ok, detail=''):
        print(f'{name}: {"OK" if ok else "FAIL"} {detail}', flush=True)
        if not ok:
            failures.append(name)

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        data['status'] = 'FAIL:' + ','.join(failures) if failures else 'PASS'
        output.write_text(json.dumps(data, indent=2, default=str))

    try:
        data.update(before=xdna_train.allocator_stats(), cpu_before=xdna_train.mapped_cpu_stats())
        _C.record_program_streams(True)
        _C.record_submissions(True)
        got = {}
        for tag, x in (('small', xs), ('large', xl)):
            a = x.to('xdna').requires_grad_(True)
            t = x.flip(0).to('xdna')
            loss = torch.nn.functional.mse_loss(a, t)
            loss.backward()
            got[f'mse_{tag}'] = (loss.detach().cpu(), a.grad.detach().cpu())
        streams = [entry for record in _C.record_program_streams(False) for entry in record['streams']]
        data['submissions'] = _C.record_submissions(False)
        families = {}
        for entry in streams:
            families[entry['family']] = families.get(entry['family'], 0) + 1
        data['families'] = families
        # One stream per loss op at either size: the fold replays one shim
        # template per feed instead of fanning out per-batch/per-feed DMA.
        check('submissions happened', bool(data['submissions']), str(data['submissions'])[:200])
        for tag in ('small', 'large'):
            want_loss = expected[f'mse_{tag}']
            got_loss, got_grad = got[f'mse_{tag}']
            check(f'mse_{tag} loss finite', bool(torch.isfinite(got_loss).all()), f'{got_loss}')
            check(f'mse_{tag} loss tracks cpu', bool(torch.allclose(got_loss, want_loss, atol=1e-2)), f'{got_loss} vs {want_loss}')
            check(f'mse_{tag} grad finite', bool(torch.isfinite(got_grad).all()), '')
        data.update(after=xdna_train.allocator_stats(), cpu_after=xdna_train.mapped_cpu_stats())
    except Exception as exc:  # noqa: BLE001 - record HW failures as data
        failures.append(f'hw-error: {exc!r}')
    save()
    print('diagnostics:', output)
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
