#!/usr/bin/env python3
"""Full-width B8 VGG classifier forward/backward numerical fixture.

Run in a cgroup capped at 16 GiB RAM and 2 GiB swap. CPU-only mode does
not import the backend. Hardware mode requires XDNA_BUILD_JOBS=1 or 2.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')

import torch
import torch.nn.functional as F
from npu_tolerance import within

SHAPES = ((4096, 25088), (4096, 4096), (100, 4096))
NAMES = ('pool', 'linear1', 'relu1', 'dropout1', 'linear2', 'relu2', 'dropout2',
         'logits', 'loss', 'dproducer', 'dw1', 'dw2', 'dw3', 'db1', 'db2', 'db3')


def fixture(dtype):
    # Sparse but distinct signed inputs and weights keep all full-size roots and
    # gradients while avoiding a constant/collapsed classifier.
    x = (((torch.arange(8 * 512 * 4 * 4).reshape(8, 512, 4, 4) * 13) % 31 - 15) / 32).to(dtype)
    weights, biases = [], []
    for layer, (rows, cols) in enumerate(SHAPES):
        ids = torch.arange(rows)
        w = torch.zeros(rows, cols, dtype=dtype)
        w[ids, (383 * ids + layer * 7 + 1) % cols] = .5
        w[ids, (383 * ids + layer * 7 + 2) % cols] = -.25
        weights.append(w.requires_grad_())
        biases.append((((ids * 7 + layer) % 17 - 8) / 64).to(dtype).requires_grad_())
    return x, weights, biases, torch.tensor([3, 17, 29, 41, 53, 67, 79, 97])


def evaluate(producer, weights, biases, labels):
    pooled = F.adaptive_avg_pool2d(producer, (7, 7))
    h1 = F.linear(pooled.flatten(1), weights[0], biases[0])
    r1 = F.relu(h1)
    d1 = F.dropout(r1, p=.5, training=True)
    h2 = F.linear(d1, weights[1], biases[1])
    r2 = F.relu(h2)
    d2 = F.dropout(r2, p=.5, training=True)
    logits = F.linear(d2, weights[2], biases[2])
    loss = F.cross_entropy(logits, labels)
    grads = torch.autograd.grad(loss, (producer, *weights, *biases))
    return (pooled, h1, r1, d1, h2, r2, d2, logits, loss, *grads)


def reference(dtype, rng):
    x, weights, biases, labels = fixture(dtype)
    torch.set_rng_state(rng)
    return tuple(t.detach() for t in evaluate(x.requires_grad_(), weights, biases, labels))


def check_dropout(result, reference_result=None):
    for relu_index, drop_index in ((2, 3), (5, 6)):
        relu, dropped = result[relu_index], result[drop_index]
        positive = relu > 0
        assert positive.any() and (positive & (dropped == 0)).any() and (dropped != 0).any()
        torch.testing.assert_close(dropped[dropped != 0], 2 * relu[dropped != 0], rtol=0, atol=0)
        if reference_result is not None:
            # Compare the actual random mask only where both ReLUs are positive.
            ref_relu, ref_drop = reference_result[relu_index], reference_result[drop_index]
            common = positive & (ref_relu > 0)
            assert common.any()
            torch.testing.assert_close(dropped[common] != 0, ref_drop[common] != 0, rtol=0, atol=0)


def checked_references(rng):
    bf16 = reference(torch.bfloat16, rng)
    fp32 = reference(torch.float32, rng)
    for name, b, f in zip(NAMES, bf16, fp32, strict=True):
        assert torch.isfinite(b).all() and torch.isfinite(f).all(), name
        assert torch.count_nonzero(b) and torch.count_nonzero(f), name
        assert within(b, b, f)[0], name
    for result in (bf16, fp32):
        assert (result[1] < 0).any() and (result[1] > 0).any()
        assert (result[4] < 0).any() and (result[4] > 0).any()
        check_dropout(result)
    check_dropout(bf16, fp32)
    print('Full-width BF16/FP32 CPU oracles and matching dropout masks PASS', flush=True)
    return bf16, fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-oracle-only', action='store_true')
    parser.add_argument('--output', type=Path, help='pre-observer evidence and numerical results')
    args = parser.parse_args()
    cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().split('::', 1)[1].strip().lstrip('/')
    for name, maximum in (('memory.max', 16 << 30), ('memory.swap.max', 2 << 30)):
        value = (cgroup / name).read_text().strip()
        assert value.isdigit() and int(value) <= maximum, (name, value, 'run under a capped cgroup')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = torch.get_rng_state().clone()
    if args.cpu_oracle_only:
        checked_references(rng)
        return

    def memory(stage):
        stats = {key: int((cgroup / key).read_text()) for key in
                 ('memory.current', 'memory.peak', 'memory.swap.current')}
        print(f'{stage}: {stats}', flush=True)
        return stats

    assert 1 <= int(os.environ.get('XDNA_BUILD_JOBS', '0')) <= 2
    import xdna_train
    from xdna_train.device import _C
    from xdna_tools.design_sources import program_source_identity

    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    x, host_weights, host_biases, labels = fixture(torch.bfloat16)
    image = x.to('xdna').requires_grad_()
    weights = [w.detach().to('xdna').requires_grad_() for w in host_weights]
    biases = [b.detach().to('xdna').requires_grad_() for b in host_biases]
    del host_weights, host_biases, x
    labels = labels.to('xdna')
    identity = torch.eye(512, dtype=torch.bfloat16).reshape(512, 512, 1, 1).to('xdna')
    _C.count_program_streams(True)
    xdna_train.reset_mapped_cpu_stats()
    before = xdna_train.allocator_stats()
    graph = []
    designs = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
    evidence = {'native': _C.__name__, 'compiler': program_source_identity(designs), 'status': 'running',
                'memory': {'start': memory('Before device capture')}}
    try:
        torch.set_rng_state(rng)
        with xdna_train.lazy_graph_capture() as graph:
            producer = F.conv2d(image, identity)
            output = tuple(t.detach() for t in evaluate(producer, weights, biases, labels))
        evidence['memory']['before_sync'] = memory('Before device sync')
        xdna_train.synchronize()
        evidence['memory']['after_sync'] = memory('After device sync')
    finally:
        evidence.update(graph=graph, before=before, after=xdna_train.allocator_stats(),
                        cpu=xdna_train.mapped_cpu_stats(), streams=_C.count_program_streams(False))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(evidence, indent=2))
    for key in ('lazy_consumed', 'lazy_materialized'):
        assert evidence['after'][key] == before[key], key
    assert not {k: v for k, v in evidence['cpu'].items()
                if (k.startswith('aten::') or 'cpu_mapped' in k or
                    k in ('npu_conv3x3w.dw.unpack', 'npu_chain.coef_field_host')) and v['calls']}, evidence['cpu']
    counts = [node['op'] for node in graph]
    assert counts.count('xdna::_image_linear.') == 12, counts
    plan = _C.plan_step_graph(graph)
    required = ('aten::relu.', 'aten::threshold_backward.', 'aten::_log_softmax.',
                'aten::nll_loss_forward.', 'aten::nll_loss_backward.', 'aten::_log_softmax_backward_data.')
    for op in required:
        places = [placement for _, name, placement in plan['placement'] if name == op]
        assert places and all(not p.startswith('host:') for p in places), (op, places)
    products = [placement for _, name, placement in plan['placement'] if name == 'aten::mul.out']
    assert len(products) == 6 and all(not p.startswith('host:') for p in products), products
    families = evidence['streams']
    batch, channels = 8, 512
    # Four original CE operations, each running one float_ce frame per row.
    assert families.get('conv3x3w', 0) and families.get('conv3x3w_dw', 0) and families.get('float_ce') == 4 * batch, families
    # One task per image, per 64-channel group and per output pixel. Each
    # stream carries up to 16 tasks. Forward and backward tile separately.
    groups = batch * (channels // 64)
    assert families.get('adaptive_pool') == ((49 * groups + 15) // 16 + (16 * groups + 15) // 16), families
    del producer, image, weights, biases
    bf16, fp32 = checked_references(rng)
    evidence['memory']['oracles'] = memory('After CPU references')
    metrics = {}
    observed_small = {}
    for name, got, b, f in zip(NAMES, output, bf16, fp32, strict=True):
        observed = got.detach().cpu()
        ok, error, bound = within(observed, b, f)
        metrics[name] = dict(ok=ok, error=error, bound=bound)
        if name in ('relu1', 'dropout1', 'relu2', 'dropout2'):
            observed_small[name] = observed
    evidence['numeric'] = metrics
    if args.output:
        args.output.write_text(json.dumps(evidence, indent=2))
    assert all(m['ok'] for m in metrics.values()), metrics
    check_dropout([None, None, observed_small['relu1'], observed_small['dropout1'], None,
                   observed_small['relu2'], observed_small['dropout2']], bf16)
    evidence.update(status='PASS', numeric=metrics)
    if args.output:
        args.output.write_text(json.dumps(evidence, indent=2))
    print('Full-width VGG classifier numerical and residency checks PASS', flush=True)


if __name__ == '__main__':
    main()
