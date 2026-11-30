"""Conv → tracked BatchNorm device running-stat updates, including retained aliases."""
import argparse
from contextlib import nullcontext
import os

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_bn_running_stats_hw import MARKER, inputs, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels', type=int, choices=(32, 64, 128), default=64)
    parser.add_argument('--terminal', action='store_true',
                        help='end at BatchNorm, with no downstream coefficient consumer')
    args = parser.parse_args()
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    torch.set_num_threads(4)
    channels = args.channels
    first = nn.Conv2d(channels, channels, 1, bias=False).bfloat16()
    last = nn.Conv2d(channels, channels, 1, bias=False).bfloat16()
    with torch.no_grad():
        nn.init.dirac_(first.weight)
        nn.init.dirac_(last.weight)
    first, last = first.to('xdna'), last.to('xdna')
    weight = torch.ones(channels, dtype=torch.bfloat16).to('xdna')
    bias = torch.zeros(channels, dtype=torch.bfloat16).to('xdna')
    mean = torch.zeros(channels, dtype=torch.bfloat16).to('xdna')
    variance = torch.ones(channels, dtype=torch.bfloat16).to('xdna')
    mean_alias, variance_alias = mean.detach(), variance.detach()
    expected_mean, expected_variance = torch.zeros(channels), torch.ones(channels)
    for step in range(3):
        host_x = inputs(channels, step)
        expected_mean, expected_variance = update(expected_mean, expected_variance, host_x)
        x = host_x.to('xdna')
        before = xdna_train.allocator_stats()
        mapped_before = xdna_train.mapped_cpu_stats().get(MARKER, {}).get('calls', 0)
        with torch.no_grad(), (xdna_train.lazy_graph_capture() if args.terminal else nullcontext([])) as graph:
            if args.terminal:
                y = F.batch_norm(first(x), mean, variance, weight, bias, training=True, momentum=.1, eps=1e-5)
            else:
                y = last(F.leaky_relu(F.batch_norm(first(x), mean, variance, weight, bias, training=True,
                                                    momentum=.1, eps=1e-5), .25))
            xdna_train.synchronize()
        after = xdna_train.allocator_stats()
        mapped_after = xdna_train.mapped_cpu_stats().get(MARKER, {}).get('calls', 0)
        assert mapped_after == mapped_before, (step, mapped_before, mapped_after)
        assert after['bn_device_running_updates'] - before['bn_device_running_updates'] == 1, (step, before, after)
        if args.terminal:
            from xdna_train.device import _C
            plan = _C.plan_step_graph(graph)
            stages = plan['stages']
            assert [stage['kind'] for stage in stages] == ['conv', 'bn'], (step, plan['placement'], stages)
            bn_node = stages[-1]['node']
            submissions = [sub for sub in plan['submissions'] if f'bn#{bn_node}' in sub['stages']]
            assert len(submissions) == 1 and submissions[0]['stages'][-1] == f'bn#{bn_node}', submissions
            assert after['bn_device_saved_pairs'] - before['bn_device_saved_pairs'] == 1, (step, before, after)
            for counter in ('lazy_consumed', 'lazy_materialized'):
                assert after[counter] == before[counter], (step, counter, before, after)
        assert y.shape == x.shape
        got_mean, got_variance = mean_alias.cpu().float(), variance_alias.cpu().float()
        assert torch.equal(got_mean, expected_mean), (step, got_mean, expected_mean)
        assert torch.equal(got_variance, expected_variance), (step, got_variance, expected_variance)
        print(f'C{channels} step {step + 1}: device update and retained aliases exact', flush=True)
    print('TRACKED CONV BATCHNORM RUNNING STATS OK')


if __name__ == '__main__':
    main()
