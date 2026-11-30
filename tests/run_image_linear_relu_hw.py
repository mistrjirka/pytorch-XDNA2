#!/usr/bin/env python3
"""Original image Linear → ReLU → Linear → BF16 CE handoff, including backward."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')

import torch
import torch.nn.functional as F
from npu_tolerance import within


def fixture(dtype, channels):
    k = channels * 49
    x = ((torch.arange(2*k).reshape(2, channels, 7, 7) * 13 % 17 - 8) / 64).to(dtype)
    shapes = ((192, k), (100, 192))
    params = []
    for rows, cols in shapes:
        ids = torch.arange(rows)
        w = torch.zeros(rows, cols, dtype=dtype)
        w[ids, (383*ids+1) % cols] = .5
        w[ids, (383*ids+2) % cols] = -.25
        bias = ((ids % 11 - 5) / 64).to(dtype)
        params.extend((w, bias))
    return x, params, torch.tensor([3, 97])


def evaluate(x, params, labels, dropout):
    h = F.linear(x.flatten(1), *params[:2])
    relu = F.relu(h)
    activated = (relu,)
    if dropout:
        activated += (F.dropout(relu, p=.5, training=True),)
    logits = F.linear(activated[-1], *params[2:])
    loss = F.cross_entropy(logits, labels)
    grads = torch.autograd.grad(loss, (x, *params))
    return (h, *activated, logits, loss, *grads)


def reference(dtype, channels, dropout):
    x, params, labels = fixture(dtype, channels)
    if dropout:
        torch.manual_seed(42)
    return tuple(t.detach() for t in evaluate(x.requires_grad_(), [p.requires_grad_() for p in params], labels, dropout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels', type=int, choices=(128, 512), default=128)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dropout', action='store_true', help='exercise training-mode dropout after ReLU')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--cpu-oracle-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    bf16, fp32 = (reference(dtype, args.channels, args.dropout) for dtype in (torch.bfloat16, torch.float32))
    assert torch.any(bf16[0] < 0) and torch.any(bf16[0] > 0)
    assert all(torch.isfinite(t).all() and torch.count_nonzero(t) for t in bf16)
    if args.dropout:
        relu, dropped = bf16[1:3]
        assert ((relu > 0) & (dropped == 0)).any()
        torch.testing.assert_close(dropped[dropped != 0], 2*relu[dropped != 0], rtol=0, atol=0)
    if args.cpu_oracle_only:
        print('Image Linear and ReLU CPU oracles PASS')
        return

    import xdna_train
    from xdna_train.device import _C

    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    x, params, labels = fixture(torch.bfloat16, args.channels)
    x = x.to('xdna').requires_grad_()
    params = [p.to('xdna').requires_grad_() for p in params]
    labels = labels.to('xdna')
    identity = torch.eye(args.channels, dtype=x.dtype).reshape(args.channels, args.channels, 1, 1).to('xdna')
    compiler = None
    evidence = {'native': _C.__name__, 'channels': args.channels, 'dropout': args.dropout, 'status': 'running'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2))

    try:
        from xdna_tools.design_sources import program_source_identity
        evidence['compiler'] = program_source_identity(Path(__file__).resolve().parents[1] / 'xdna_train/_designs')
        if args.plan_only:
            compiler = tempfile.TemporaryDirectory(prefix='dense-relu-false-compiler-')
            _C.configure_program_compiler(compiler.name, evidence['compiler'], ['/bin/false'])
        _C.take_program_schedules()
        _C.record_program_streams(True)
        _C.record_submissions(True)
        xdna_train.reset_mapped_cpu_stats()
        evidence['before'] = xdna_train.allocator_stats()
        graph = []
        try:
            if args.dropout:
                torch.manual_seed(42)
            with xdna_train.lazy_graph_capture() as graph:
                output = evaluate(F.conv2d(x, identity), params, labels, args.dropout)
            xdna_train.synchronize()
        finally:
            evidence.update(graph=graph, records=_C.record_program_streams(False),
                            submissions=_C.record_submissions(False), schedules=_C.take_program_schedules(),
                            after=xdna_train.allocator_stats(), cpu=xdna_train.mapped_cpu_stats())
            save()
            evidence['plan'] = _C.plan_step_graph(graph)
        counts = [node['op'] for node in graph]
        assert counts.count('xdna::_image_linear.') == 8, counts
        ce = {'aten::_log_softmax.', 'aten::nll_loss_forward.', 'aten::nll_loss_backward.', 'aten::_log_softmax_backward_data.'}
        assert ce <= set(counts)
        for op in ('aten::relu.', 'aten::threshold_backward.', *sorted(ce)):
            places = [placement for _, name, placement in evidence['plan']['placement'] if name == op]
            assert len(places) == 1 and not places[0].startswith('host:'), (op, places)
        if args.dropout:
            products = [placement for _, name, placement in evidence['plan']['placement'] if name == 'aten::mul.out']
            assert len(products) == 3 and all(not p.startswith('host:') for p in products), products
        if args.plan_only:
            assert not evidence['submissions'] and not evidence['records']
            evidence['status'] = 'zero-dispatch original events PASS'
        else:
            for key in ('lazy_consumed', 'lazy_materialized'):
                assert evidence['after'][key] == evidence['before'][key], key
            host_ops = ('cpu_mapped', 'aten::relu', 'aten::threshold_backward', 'aten::_log_softmax',
                        'aten::nll_loss', 'image_linear.cpu_mapped', 'aten::mul.out')
            assert not {k: v for k, v in evidence['cpu'].items() if any(x in k for x in host_ops) and v['calls']}
            families = [s['family'] for r in evidence['records'] for s in r['streams']]
            assert 'conv3x3w' in families and 'conv3x3w_dw' in families and families.count('float_ce') == 8
            metrics = []
            for got, expected, f in zip(output, bf16, fp32, strict=True):
                ok, error, bound = within(got.detach().cpu(), expected, f)
                metrics.append({'ok': ok, 'error': error, 'bound': bound})
            evidence['numeric'] = metrics
            assert all(m['ok'] for m in metrics), metrics
            if args.dropout:
                # Check dropout's mask separately from the general dW oracle.
                relu, dropped = (t.detach().cpu() for t in output[1:3])
                torch.testing.assert_close(dropped[relu > 0] != 0, bf16[2][relu > 0] != 0, rtol=0, atol=0)
                torch.testing.assert_close(dropped[dropped != 0], 2*relu[dropped != 0], rtol=0, atol=0)
            evidence['status'] = 'strict image Linear / ReLU / BF16 CE handoff PASS'
        print(evidence['status'], flush=True)
    except BaseException as exc:
        evidence.update(status='FAIL', error=repr(exc))
        raise
    finally:
        save()
        if compiler is not None:
            compiler.cleanup()


if __name__ == '__main__':
    main()
