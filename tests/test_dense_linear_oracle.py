"""P0 CPU-only dense/window arithmetic model; no device or compiler imports."""
import pytest
import torch
from torch.nn import functional as F

from npu_tolerance import within


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def bfp16ebs8(rows, *, weights=False):
    """Quantize consecutive reduction-axis groups of eight, with signed mantissas.

    A uses the intrinsic model from the 2026-11-18 dW oracle (carry on
    overflow). B uses the existing Adam pack_half quantizer (same exponent,
    but saturates the mantissa). Only normal finite inputs and zeros are modeled.
    """
    blocks = rows.reshape(*rows.shape[:-1], -1, 8)
    exponent = torch.frexp(blocks.abs().amax(dim=-1, keepdim=True))[1] - 7
    mantissa = torch.ldexp(blocks, -exponent).round()
    if weights:
        return torch.ldexp(mantissa.clamp(-128, 127), exponent).reshape_as(rows)
    exponent = exponent + (mantissa > 127).any(dim=-1, keepdim=True)
    return torch.ldexp(torch.ldexp(blocks, -exponent).round(), exponent).reshape_as(rows)


def dense_accumulators(a, rows, bias=None):
    """Simulate both policies using FP32 partials for each 64-channel tap call.

    CPU BLAS does not promise bitwise AIE MAC order within a 64-lane chunk;
    the normal fixtures compare against the unchanged error bound, and the
    exactly representable witness below isolates boundary rounding.
    """
    acc32 = torch.zeros((a.shape[0], rows.shape[0]), dtype=torch.float32)
    running = acc32.clone()
    for start in range(0, a.shape[1], 64):
        aa, bb = a[:, start:start + 64], rows[:, start:start + 64]
        pad = 64 - aa.shape[-1]
        partial = (bfp16ebs8(F.pad(aa.float(), (0, pad)))
                   @ bfp16ebs8(F.pad(bb.float(), (0, pad)), weights=True).T)
        acc32 += partial
        running = (running + partial).bfloat16().float()
    if bias is not None:
        # Ones chunk: one exact 1 in the activation, one quantized weight per
        # output channel; it participates in the same accumulator as products.
        quantized_bias = bfp16ebs8(F.pad(bias.float()[:, None], (0, 7)), weights=True)[:, 0]
        acc32 += quantized_bias
        running += quantized_bias
    return acc32.bfloat16(), running.bfloat16()


# Cover every requested axis value in each direction, not the Cartesian product.
@pytest.mark.parametrize("k,o,b", [(25088, 4096, 3), (784, 1000, 257), (4097, 4097, 8), (65536 + 64, 100, 1)])
@pytest.mark.parametrize("transpose", [False, True], ids=["forward", "dx"])
def test_p0_dense_error(k, o, b, transpose):
    rng = torch.Generator().manual_seed(82431)
    weight = torch.randn(o, k, generator=rng)
    rows = weight.T if transpose else weight
    a = torch.randn(b, rows.shape[1], generator=rng)
    bias = None if transpose else torch.randn(o, generator=rng)
    bias_bf = None if bias is None else bias.bfloat16()
    exact = F.linear(a, rows, bias)
    a, rows = a.bfloat16(), rows.bfloat16()
    bf16 = F.linear(a, rows, bias_bf)
    acc32, running = dense_accumulators(a, rows, bias_bf)
    ok, error, bound = within(acc32, bf16, exact)
    print(f"{('dx' if transpose else 'fwd')} {k=},{o=},{b=}: "
          f"acc32={error:.6f}, running={within(running, bf16, exact)[1]:.6f}, limit={bound:.6f}")
    assert ok, (error, bound)


@pytest.mark.parametrize("k,o,transpose", [(25088, 100, False), (65600, 100, False), (784, 4097, True)])
def test_p0_bf16_running_sum_loses_exact_small_chunks(k, o, transpose):
    reduction, outputs = (o, k) if transpose else (k, o)
    a = torch.ones((3, reduction), dtype=torch.bfloat16)
    # Exactly 1.5 after the first chunk, then +1.5*2^-10 per full chunk;
    # each increment is below half a BF16 ULP at 1.5 and is lost independently.
    weights = torch.full((outputs, reduction), 1.5 * 2.0**-16, dtype=torch.bfloat16)
    weights[:, :64] = 1.5 * 2.0**-6
    rows = weights.T.contiguous().T if transpose else weights
    exact = torch.full((3, outputs), 1.5 + (reduction - 64) * 1.5 * 2.0**-16)
    bf16 = F.linear(a, rows)
    acc32, running = dense_accumulators(a, rows)
    torch.testing.assert_close(acc32, exact.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(bf16, acc32, rtol=0, atol=0)
    torch.testing.assert_close(running, torch.full_like(running, 1.5), rtol=0, atol=0)
    ok, error, bound = within(running, bf16, exact)
    print(f"{('dx' if transpose else 'fwd')} exact {reduction=}: running={error:.6f}, limit={bound:.6f}")
    assert not ok, (error, bound)


def test_p0_bias_is_added_before_narrowing():
    a = torch.ones((1, 64), dtype=torch.bfloat16)
    rows = torch.zeros((1, 64), dtype=torch.bfloat16)
    rows[0, 0], rows[0, 8] = 1.5, 2.0**-9
    bias = torch.tensor([2.0**-8], dtype=torch.bfloat16)
    acc32, running = dense_accumulators(a, rows, bias)
    assert acc32.item() == 1.5 + 2.0**-7
    assert running.item() == 1.5
