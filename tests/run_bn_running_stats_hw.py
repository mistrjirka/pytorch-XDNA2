"""Tracked BF16 BatchNorm running-stat mutation and pre-observer host crossing."""
import argparse
import os

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
import torch
import torch.nn.functional as F


MARKER = 'aten::native_batch_norm.lazy'


def bf(value):
    return value.to(torch.bfloat16).float()


def inputs(channels, step):
    # Integer BFP values make the FP32 sums and squared sums exact. Vary both
    # sign and channel/step means, rather than exercising only zero means.
    pattern = torch.tensor([-2., -1., 1., 2.]).repeat(32).reshape(2, 1, 8, 8)
    offsets = (torch.arange(channels) % 7 - 3).reshape(1, channels, 1, 1)
    return (pattern * (step + 1) + offsets + step - 1).to(torch.bfloat16)


def update(mean, variance, x, momentum=.1):
    # This deliberately models the existing implementation, not native ATen's
    # different running-variance rounding order. The integer fixture makes the
    # statistics exact before their explicit BF16 rounding.
    values = x.double()
    batch_mean = bf(values.mean((0, 2, 3)))
    biased = bf(((values - batch_mean.double()[None, :, None, None]) ** 2).mean((0, 2, 3)))
    count = x.numel() // x.shape[1]
    unbiased = (biased.double() * count / (count - 1)).float()
    mom = bf(torch.tensor(momentum))
    keep = bf(1. - mom)
    return (bf(bf(mom * batch_mean) + bf(keep * mean)),
            bf(bf(mom * unbiased) + bf(keep * variance)))


def oracle(channels):
    mean = torch.zeros(channels)
    variance = torch.ones(channels)
    result = []
    for step in range(3):
        mean, variance = update(mean, variance, inputs(channels, step))
        result.append((mean, variance))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle-only', action='store_true', help='validate the host model without importing the backend')
    parser.add_argument('--channels', type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    expected = oracle(args.channels)
    # Fixed independent values pin the nested rounding and unbiased correction.
    assert [(m[3].item(), v[3].item()) for m, v in expected] == [
        (-0.10009765625, 1.1484375), (-0.08984375, 2.03125),
        (0.01953125, 4.09375)]
    if args.oracle_only:
        print('TRACKED BN HOST ORACLE OK')
        return

    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    mean = torch.zeros(args.channels, dtype=torch.bfloat16).to('xdna')
    variance = torch.ones(args.channels, dtype=torch.bfloat16).to('xdna')
    # Retain aliases before mutation; reading them later checks the original
    # storage, not a separately returned tensor or a fresh running-stat object.
    mean_alias, variance_alias = mean.detach(), variance.detach()
    for step, (want_mean, want_variance) in enumerate(expected):
        x = inputs(args.channels, step).to('xdna')
        before = xdna_train.mapped_cpu_stats().get(MARKER, {}).get('calls', 0)
        y = F.batch_norm(x, mean, variance, training=True, momentum=.1, eps=1e-5)
        xdna_train.synchronize()
        assert y.shape == x.shape
        # Snapshot before any CPU observations; CPU reference work and copies
        # cannot be mistaken for this production event.
        after = xdna_train.mapped_cpu_stats().get(MARKER, {}).get('calls', 0)
        assert after - before == 1, (step, before, after)
        got_mean, got_variance = mean_alias.cpu().float(), variance_alias.cpu().float()
        assert torch.equal(got_mean, want_mean), (step, got_mean, want_mean)
        assert torch.equal(got_variance, want_variance), (step, got_variance, want_variance)
        print(f'step {step + 1}: production {MARKER} calls={after - before}, alias stats exact', flush=True)
    print('TRACKED BN RUNNING STATS OK')


if __name__ == '__main__':
    main()
