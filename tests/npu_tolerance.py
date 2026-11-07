"""The NPU accuracy rule of the hardware tests: a value's error vs CPU fp32 is
at most three times CPU bf16's error plus 2^-5.

The NPU conv rounds its operands to bfp16 (8-value blocks, one exponent):
about 1 % relative error per conv pass where CPU bf16 has 0.2-0.4 %, so a
value behind a few convs is ~3 % off (run_lazy_pointwise's conv -> leaky ->
conv dX: 3.2 %, CPU bf16 0.26 %). BatchNorm sums cancel and amplify that:
run_conv_epilogue's n1.bias is 11.7 % / 14.7 % off against CPU bf16's 3.9 % /
5.4 %, the same with the old per-op path. A real defect sits above it (the
border bug grad_rows fixed: run_conv_prologue's n0.bias 16 % against a 12 %
bound).

The reference must not depend on an NPU feature switch: with the per-op
conv runtime gone (plan step 6) a switched off feature runs on the CPU.
"""
import torch


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def within(got: torch.Tensor, bf16: torch.Tensor, fp32: torch.Tensor):
    """(ok, error vs fp32, bound) for an NPU value against CPU bf16 / fp32."""
    error = rel(got, fp32)
    bound = 3.0 * rel(bf16, fp32) + 2.0 ** -5
    return error <= bound, error, bound
