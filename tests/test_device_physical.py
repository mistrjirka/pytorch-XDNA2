from __future__ import annotations

import os

import pytest
import torch

import xdna_train


pytestmark = pytest.mark.skipif(
    os.environ.get("XDNA_TRAIN_PHYSICAL") != "1",
    reason="set XDNA_TRAIN_PHYSICAL=1 to run physical XDNA2 tests",
)


def test_xrt_backed_roundtrip() -> None:
    x_cpu = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    x = x_cpu.to("xdna")
    assert x.device.type == "xdna"
    assert xdna_train.is_xrt_backed(x)
    assert xdna_train.bo_handle(x) != 0
    torch.testing.assert_close(x.cpu(), x_cpu)


def test_boxed_cpu_fallback_is_scalar_bookkeeping_only() -> None:
    from xdna_train.device import _load_native

    native = _load_native()
    scalar = torch.tensor(7.0).to('xdna')
    vector = torch.tensor([7.0]).to('xdna')
    native.reset_fallback_stats()
    assert scalar.item() == 7.0
    for tensor in (scalar, vector):
        with pytest.raises(RuntimeError, match=r'XDNA missing coverage: aten::nonzero'):
            torch.ops.aten.nonzero.default(tensor)
    with pytest.raises(RuntimeError, match=r'XDNA missing coverage: aten::_local_scalar_dense'):
        torch.ops.aten._local_scalar_dense.default(vector)
    stats = native.fallback_stats()
    assert set(stats) == {'aten::_local_scalar_dense'}
    assert stats['aten::_local_scalar_dense']['calls'] == 1
    assert stats['aten::_local_scalar_dense']['non_scalar_calls'] == 0


def test_rectangular_bf16_gemm_matches_cpu() -> None:
    torch.manual_seed(2026)
    a_cpu = (torch.randn(256, 768) * 0.03).bfloat16()
    b_cpu = (torch.randn(768, 3072) * 0.03).bfloat16()
    out = a_cpu.to("xdna") @ b_cpu.to("xdna")
    assert out.device.type == "xdna"
    assert xdna_train.is_xrt_backed(out)
    expected = (a_cpu.float() @ b_cpu.float()).bfloat16()
    torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.002)


def test_autograd_keeps_gradients_on_xdna() -> None:
    torch.manual_seed(20261003)
    a = (torch.randn(256, 768) * 0.03).bfloat16().to("xdna").requires_grad_(True)
    b = (torch.randn(768, 3072) * 0.03).bfloat16().to("xdna").requires_grad_(True)
    (a @ b).float().square().mean().backward()
    assert a.grad is not None and a.grad.device.type == "xdna"
    assert b.grad is not None and b.grad.device.type == "xdna"


def test_allocator_reuses_storage() -> None:
    xdna_train.empty_cache()
    before = xdna_train.allocator_stats()
    x = torch.empty((256, 768), dtype=torch.bfloat16, device="xdna")
    del x
    first = xdna_train.allocator_stats()
    y = torch.empty((256, 768), dtype=torch.bfloat16, device="xdna")
    del y
    second = xdna_train.allocator_stats()
    assert first["fresh_allocations"] >= before["fresh_allocations"] + 1
    assert second["reuses"] >= first["reuses"] + 1


@pytest.mark.parametrize('size', (16, 32))
def test_batch4_conv_backward_matches_cpu(size: int) -> None:
    from npu_tolerance import within

    rng = torch.Generator().manual_seed(20261004 + size)
    x = (torch.randn(4, 64, size, size, generator=rng) / 16).contiguous(memory_format=torch.channels_last)
    w = torch.randn(64, 64, 3, 3, generator=rng) / 32
    dy = (torch.randn(x.shape, generator=rng) / 16).contiguous(memory_format=torch.channels_last)
    params = ([1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False])
    cpu_bf16 = torch.ops.aten.convolution_backward(dy.bfloat16(), x.bfloat16(), w.bfloat16(), None, *params)
    cpu_fp32 = torch.ops.aten.convolution_backward(dy, x, w, None, *params)
    actual = torch.ops.aten.convolution_backward_overrideable(
        dy.to('xdna', torch.bfloat16), x.to('xdna', torch.bfloat16), w.to('xdna', torch.bfloat16), *params)
    torch.xdna.synchronize()
    for name, got, bf, fp in zip(('dX', 'dW'), actual[:2], cpu_bf16[:2], cpu_fp32[:2], strict=True):
        ok, error, bound = within(got.cpu(), bf, fp)
        assert ok, f'{name}: {error} exceeds {bound}'


def test_add_out_matches_cpu() -> None:
    torch.manual_seed(20261004)
    a_cpu = (torch.randn(4, 128, 146, 141) * 0.01).bfloat16().contiguous(
        memory_format=torch.channels_last
    )
    b_cpu = (torch.randn(4, 128, 146, 141) * 0.01).bfloat16().contiguous(
        memory_format=torch.channels_last
    )
    a = a_cpu.to('xdna')
    b = b_cpu.to('xdna')
    out = torch.empty_like(a)
    torch.add(a, b, alpha=0.5, out=out)
    torch.xdna.synchronize()
    expected = torch.add(a_cpu, b_cpu, alpha=0.5)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_noncontiguous_compatible_view_matches_cpu() -> None:
    base_cpu = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
    base = base_cpu.to("xdna")
    sliced = torch.as_strided(base, (2, 3, 4), (24, 8, 2))
    viewed = sliced.view(6, 4)

    expected = torch.as_strided(base_cpu, (2, 3, 4), (24, 8, 2)).view(6, 4)
    assert not sliced.is_contiguous()
    torch.testing.assert_close(viewed.cpu(), expected)


def test_common_out_variants_match_cpu() -> None:
    torch.manual_seed(7)
    a_cpu = (torch.randn(8, 16) * 0.2).bfloat16()
    b_cpu = (torch.randn(8, 16) * 0.2 + 1).bfloat16()
    c_cpu = (torch.randn(8, 16) * 0.2 + 1).bfloat16()
    a = a_cpu.to("xdna")
    b = b_cpu.to("xdna")
    c = c_cpu.to("xdna")

    cases = [
        (lambda out: torch.mul(a, b, out=out),
         lambda out: torch.mul(a_cpu, b_cpu, out=out)),
        (lambda out: torch.div(a, b, out=out),
         lambda out: torch.div(a_cpu, b_cpu, out=out)),
        (lambda out: torch.sqrt(b, out=out),
         lambda out: torch.sqrt(b_cpu, out=out)),
        (lambda out: torch.addcmul(a, b, c, value=0.7, out=out),
         lambda out: torch.addcmul(a_cpu, b_cpu, c_cpu, value=0.7, out=out)),
        (lambda out: torch.addcdiv(a, b, c, value=0.7, out=out),
         lambda out: torch.addcdiv(a_cpu, b_cpu, c_cpu, value=0.7, out=out)),
        (lambda out: torch.lerp(a, b, 0.3, out=out),
         lambda out: torch.lerp(a_cpu, b_cpu, 0.3, out=out)),
        (lambda out: torch.sigmoid(a, out=out),
         lambda out: torch.sigmoid(a_cpu, out=out)),
        (lambda out: torch.sub(a, b, alpha=0.5, out=out),
         lambda out: torch.sub(a_cpu, b_cpu, alpha=0.5, out=out)),
    ]
    for xdna_op, cpu_op in cases:
        out = torch.empty_like(a)
        expected = torch.empty_like(a_cpu)
        xdna_op(out)
        cpu_op(expected)
        torch.xdna.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_addmm_bmm_out_match_cpu() -> None:
    torch.manual_seed(11)
    bias_cpu = (torch.randn(16) * 0.1).bfloat16()
    mat1_cpu = (torch.randn(32, 24) * 0.1).bfloat16()
    mat2_cpu = (torch.randn(24, 16) * 0.1).bfloat16()
    bias = bias_cpu.to("xdna")
    mat1 = mat1_cpu.to("xdna")
    mat2 = mat2_cpu.to("xdna")
    out = torch.empty((32, 16), dtype=torch.bfloat16, device="xdna")
    expected = torch.empty((32, 16), dtype=torch.bfloat16)
    torch.addmm(bias, mat1, mat2, beta=0.7, alpha=0.8, out=out)
    torch.addmm(bias_cpu, mat1_cpu, mat2_cpu, beta=0.7, alpha=0.8, out=expected)
    torch.xdna.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    a_cpu = (torch.randn(4, 8, 12) * 0.1).bfloat16()
    b_cpu = (torch.randn(4, 12, 6) * 0.1).bfloat16()
    a = a_cpu.to("xdna")
    b = b_cpu.to("xdna")
    out_bmm = torch.empty((4, 8, 6), dtype=torch.bfloat16, device="xdna")
    expected_bmm = torch.empty((4, 8, 6), dtype=torch.bfloat16)
    torch.bmm(a, b, out=out_bmm)
    torch.bmm(a_cpu, b_cpu, out=expected_bmm)
    torch.xdna.synchronize()
    torch.testing.assert_close(out_bmm.cpu(), expected_bmm, rtol=0, atol=0)
