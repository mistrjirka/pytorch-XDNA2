#!/usr/bin/env python3
"""Hardware: folded single-stream Float frame ops (elementwise + casts).

Each op below lowers through float_loss_plan chunks that used to fan out to
one stream per 16-task batch. After folding, every op emits exactly one
compute stream whose kernel loops all frames through an RTP task count while
the DMA replays one template per 256-frame wave. Integer-valued inputs keep
add/sub/mul/abs/sign/fill/casts and power-of-two divisions bit-exact, so any
wave-framing defect shows up as an exact mismatch, not a tolerance debate.
Sigmoid keeps its strict 1e-5 host bound.

Run: PYTHONPATH=<repo> python tests/run_folded_frame_hw.py [--cpu-oracle-only]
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
    modes.add_argument('--plan-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    torch.set_num_threads(4)

    # Multi-batch shapes: 8192 values = 64 chunks (old code: 4 batches),
    # 65536 values = 512 chunks = 2 DMA waves (old code: 32 batches).
    shapes = [(8, 64, 4, 4), (8, 64, 8, 8)]
    # Integer-valued inputs: exact in fp32 for add/sub/mul/abs/sign/fill,
    # and for divisions by a power of two.
    x8 = (torch.arange(8*64*4*4, dtype=torch.float32).reshape(shapes[0]) % 17 - 8)
    x64 = (torch.arange(8*64*8*8, dtype=torch.float32).reshape(shapes[1]) % 17 - 8)
    y8 = (x8 * 3 + 1)
    expected = {
        'add': x8 + y8,
        'sub': x8 - y8,
        'mul': x8 * y8,
        'abs': x8.abs(),
        'sign': torch.sgn(x8),
        'fill': torch.full_like(x8, 2.0),
        'sigmoid': torch.sigmoid(x8 / 8),
        'div': x8 / 8,  # power-of-two count is exact in binary fp
        'widen': x8.to(torch.bfloat16).float(),
        'add64': x64 + 1,
    }
    if args.cpu_oracle_only:
        for name, value in expected.items():
            assert torch.isfinite(value).all(), name
        print('CPU folded-frame oracle PASS')
        return

    import xdna_train
    from xdna_train.device import _C
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    output = args.output or Path(tempfile.mkdtemp(prefix='folded-frame-')) / 'diagnostics.json'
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

    compiler = None
    try:
        if args.plan_only:
            from xdna_tools.design_sources import program_source_identity
            compiler = tempfile.TemporaryDirectory(prefix='folded-frame-compiler-')
            _C.configure_program_compiler(compiler.name, program_source_identity(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'), ['/bin/false'])
        data.update(before=xdna_train.allocator_stats(), cpu_before=xdna_train.mapped_cpu_stats())
        _C.record_program_streams(True)
        _C.record_submissions(True)
        # Drive every folded mode through the lazy graph at multi-batch sizes.
        a = (torch.arange(x8.numel(), dtype=torch.float32).reshape(x8.shape) % 17 - 8).to('xdna')
        b = (a * 3 + 1).to('xdna')
        got = {}
        got['add'] = a + b
        got['sub'] = a - b
        got['mul'] = a * b
        got['abs'] = a.abs()
        got['sign'] = torch.sgn(a)
        got['fill'] = torch.full_like(a, 2.0)
        got['sigmoid'] = torch.sigmoid(a / 8)
        got['div'] = a / 8
        got['widen'] = a.to(torch.bfloat16).float()
        big = (torch.arange(x64.numel(), dtype=torch.float32).reshape(x64.shape) % 17 - 8).to('xdna')
        got['add64'] = big + 1
        streams = [entry for record in _C.record_program_streams(False) for entry in record['streams']]
        data['submissions'] = _C.record_submissions(False)
        families = {}
        for entry in streams:
            families[entry['family']] = families.get(entry['family'], 0) + 1
        data['families'] = families
        # One compute stream per frame op: no per-batch fan-out. Copies are
        # constant per operand (parameter_pack), never per tile.
        compute = families.get('float_loss', 0) + families.get('float_elementwise', 0) + families.get('float_sigmoid', 0)
        check('one compute stream per folded frame op', compute == len(expected),
              f'{families} for {len(expected)} ops')
        check('submissions happened', bool(data['submissions']), str(data['submissions']))
        for name, value in got.items():
            want = expected[name]
            actual = value.detach().cpu()
            if name == 'sigmoid':
                err = float((actual - want).abs().max())
                check(f'{name} within 1e-5', err <= 1e-5, f'max abs err {err}')
            else:
                mismatch = int((actual != want).sum())
                check(f'{name} bit-exact', mismatch == 0, f'{mismatch} of {actual.numel()} differ')
        check('all values finite', all(torch.isfinite(v.detach().cpu()).all() for v in got.values()))
    except BaseException as exc:
        data.update(status=f'FAIL: {type(exc).__name__}: {exc}')
        save()
        raise
    finally:
        if compiler:
            compiler.cleanup()
    save()
    print('ALL OK' if not failures else f'FAILED: {failures}', flush=True)


if __name__ == '__main__':
    main()
