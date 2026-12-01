# Coverage and numerical limits

The [current plan](../.pi/plans/main7-streaming-execution/plan.md#current-status-2026-12-01) records strict numerical results for the five zoo models and the additional coverage fixtures. Passing those fixtures is not a guarantee of support for every PyTorch operator, shape or dtype. Unsupported non-scalar operations must fail by name. See [verification](verification.md) for acceptance checks and the [October coverage audit](history/compatibility.md) for older results.

## Numerical qualifications

Packed BFP16 uses shared exponents. It is not lossless storage of ordinary BF16,
and low aggregate relative error does not guarantee small error for every output
or every low-amplitude value. Explicitly test outliers, cancellation, zero blocks,
long reductions and downstream gradient sensitivity for a new workload.

NPU convolution operands are expected to be finite. A NaN or infinite operand
gives NaN outputs for the windows it touches; the CPU reference can give signed
infinities for infinite inputs.

Convolution biases immediately before training BatchNorm are sensitive to cancellation:
large relative differences can reflect near-zero reference gradients. Check the actual
loss and gradient bounds; don't infer general numerical agreement from one aggregate
error or from exit status. The plan records the approved depthwise accumulation contract.
