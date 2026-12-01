# Full-frame XDNA Conv backward plan

> **OLD — October 2026 plan.** See the [current plan](../../.pi/plans/main7-streaming-execution/plan.md).


## Goal

Accelerate the actual style-transfer full-frame training workload, not proxy patch geometry.
The target call is ordinary PyTorch:

    model.to("xdna")
    loss.backward()

PyTorch autograd remains the graph owner. The XDNA backend implements explicit
Conv backward primitives behind `aten::convolution_backward_overrideable`.

For a 3x3 stride-1 Conv:

- dX is another virtual-im2col Conv using dY and rotated/transposed weights.
- dW is a reduction GEMM: `patches(X).T @ dY`.

## Measured real-workload baselines

BF16, CPU, 16 threads:

| shape | dX | dW | combined |
| --- | ---: | ---: | ---: |
| B4 128->128 146x141 | ~41 ms | ~54 ms | ~95 ms |
| B4 256->128 292x282 | ~281 ms | ~272 ms | ~553 ms |
| B4 256->128 584x564 | ~1050 ms | ~1047 ms | ~2097 ms |
| B4 195->64 584x564 | ~550 ms | ~544 ms | ~1094 ms |

The 256->128 @ 584x564 decoder layer is the first target.

## Phase 1: dX584

Use the existing full-frame resident XCLBIN and a dedicated `dx584`
instruction stream.

Requirements:

- BF16 dY and weights.
- Accept channels-last XDNA dY directly.
- Pack dY halo once.
- Transform/rotate weights without materializing a transposed tensor.
- Produce 256 input-gradient channels as two 128-channel output slices.
- Reuse the packed dY across both slices.
- Return compact channels-last XDNA storage.
- No NCHW round-trip between autograd nodes.

Promotion gate:

- numerical agreement with CPU within the existing BF16 tolerance;
- complete dX path, including pack/sync/output conversion, < 700 ms;
- no regression in the real full-frame training step.

## Phase 2: dW584 direct-DMA

Logical GEMM:

    [9*Cin, B*H*W] @ [B*H*W, Cout] -> [9*Cin, Cout]

For 256->128 @ 584x564:

    M = 2304
    K = 1,317,504
    N = 128

Never materialize `patches(X).T` (roughly 6 GiB in BF16).

Extend the existing virtual A-transpose/direct-DMA dW generator:

- stream X patch taps directly from activation storage;
- stream dY in the same reduction order;
- BF16 multiply with FP32 accumulation;
- runtime K loop / bounded descriptors;
- retain an output tile in FP32 accumulators across K chunks where possible;
- write dW once, then expose FP32 or narrow to BF16 according to training mode.

Promotion gate:

- correctness against CPU;
- complete dW path < 700 ms;
- dX+dW together materially beat the ~2.10 s CPU backward for this layer.

## Phase 4: extend by measured impact

After 584x564:

1. 256->128 @ 292x282
2. 195->64 @ 584x564 (pad channels internally if profitable)
3. repeated 128->128 @ 146x141 residual backward
4. stride-2 encoder backward
5. batch-2 forward family for validation

## XDNA2 anti-pattern constraints

- Do not materialize im2col matrices.
- Do not promote a primitive based only on kernel time; include pack/sync/layout.
- Do not force NCHW between producer and consumer.
- Do not create a different XRT/PDI transition for every backward sub-op.
- Do not keep enormous monotonic arenas alive merely to reduce BO allocation calls.
- Measure the exact DRIVE train/validation loop after every promoted family.
