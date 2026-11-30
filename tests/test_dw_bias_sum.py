"""CPU oracle for the exact-BF16 dY column sum attached to dW."""
import pytest
import torch


def _padded_rows(dy, *, poison):
    n, c, h, w = dy.shape
    # Include a one-pixel halo per image and the tail of the last dW group.
    channel_pad = ((c + 127) // 128) * 128
    grid = torch.full((n, h + 2, w + 2, channel_pad), poison, dtype=dy.dtype)
    grid[:, 1:-1, 1:-1, :c] = dy.permute(0, 2, 3, 1)
    rows = grid.reshape(-1, channel_pad)
    tail = torch.full(((-len(rows)) % 2048, channel_pad), poison, dtype=dy.dtype)
    return torch.cat((rows, tail))


def _column_sums(rows, channels):
    # Each core owns 32 adjacent channels. No cross-core fold, BFP conversion,
    # or BF16 intermediate partials are allowed in this result.
    return torch.cat([block.float().sum(0) for block in rows.split(32, dim=1)])[:channels].bfloat16()


@pytest.mark.parametrize('channels', [1, 3, 48, 96, 129, 201])
def test_dy_column_sums_require_zero_padding(channels):
    rng = torch.Generator().manual_seed(9)
    # Dyadic values ensure that all FP32 partial sums are exact regardless of
    # reduction order. Compare BF16 result bits, not a weakened tolerance.
    dy = (torch.randint(-63, 64, (3, channels, 7, 9), generator=rng) / 16).bfloat16()
    expected = dy.sum((0, 2, 3))
    sanitized = _column_sums(_padded_rows(dy, poison=0), channels)
    assert torch.equal(sanitized.view(torch.int16), expected.view(torch.int16))
    assert not torch.equal(_column_sums(_padded_rows(dy, poison=4), channels), expected)


def test_transposed_dy_is_the_original_gradient_not_the_kernel_second_operand():
    # TransposedPhases puts original dY on X in four phase planes, and feeds
    # the original layer input as the dW engine's nominal dY.
    original_dy = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4).bfloat16()
    kernel_dy = torch.full((1, 3, 2, 2), -3, dtype=torch.bfloat16)
    phases = torch.stack([original_dy[:, :, y::2, x::2] for y in range(2) for x in range(2)])
    # Don't narrow the four partials before combining them.
    from_x = phases.float().sum((0, 1, 3, 4)).bfloat16()
    expected = original_dy.sum((0, 2, 3))
    assert torch.equal(from_x.view(torch.int16), expected.view(torch.int16))
    assert not torch.equal(kernel_dy.sum((0, 2, 3)), expected)


def test_dy_column_sums_widen_exactly_and_narrow_once():
    # First channel loses both half-ULPs with a BF16 running sum. Second
    # channel's 1/8 is far below the BFP unit at the block's maximum of 128.
    dy = torch.tensor([[1, 2**-8, 2**-8], [128, 0.125, -128], [-1, -2**-8, -2**-8]],
                      dtype=torch.bfloat16).reshape(1, 3, 1, 3)
    got = _column_sums(_padded_rows(dy, poison=0), 3)
    expected = torch.tensor([1 + 2**-7, 0.125, -1 - 2**-7], dtype=torch.bfloat16)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(got.view(torch.int16), dy.sum((0, 2, 3)).view(torch.int16))
    rounded_each_time = (dy[0, :, 0, 0] + dy[0, :, 0, 1]) + dy[0, :, 0, 2]
    assert not torch.equal(rounded_each_time, got)
