# Combine engine

The combine engine runs elementwise products on the NPU (plan step 4b). It is
the sum engine's loop (n window sources folded into one output tile) with an
operation and a channel broadcast per source.

## Kernel

- `combine_half` (`conv3x3w_kernel.cc`, `COMBINE_ONLY`) is a separate symbol.
  `materialize_half` keeps its exact code (verified by disassembly), so no
  image without a combine changes.
- Byte j of the `ops` argument is source j's mode (sources 4 and later use 0):
  - bits 0-1: 0 add, 1 multiply, 2 subtract (accumulator minus source).
    Source 0 always copies.
  - bits 2-5: a broadcast count b (0 = none). The source is one channel. Its
    channel 0 goes to channels 0..b-1 (b <= 8), every other channel 0.
- Products and sums round once to nearest even from the exact fp32 result, as
  torch does for bf16. A bf16 product is exact in fp32, so results are
  bit-equal to torch.
- The broadcast rewrites the acquired window in place before the loop: the
  core owns it until release. It is a scalar, out-of-line helper with
  unrolling off. Only small tensors (a 1-channel mask) broadcast, and code is
  the limit: inlined or unrolled, it cost up to 2.6 KB.
- Measured (`-O2`): `combine_half` 672 code bytes, 64 frame bytes;
  `broadcast_channel` 272 code bytes. `materialize_half` is 368.

## Program and stream

- Catalogue engine `combine` (`engine_catalogue.py`): stream selector
  `combine`, matched before `sum`. Its kernel also runs plain sums and
  materializations (zero operations), so an image with it never links
  `materialize_half` too. Compatibility programs (no selection) keep
  `materialize_half`.
- Stream option `combine` (`conv3x3w.stream_schedule`, key `_lW`): needs a
  selected sum of at least two sources.
- `RTP_COMB = RTP_OFFS[0]`: the 64-word runtime-parameter block is full (word
  63 selects the dispatch). A window transform runs no taps (`rtp[0] = 0`),
  so it reuses class 0's first tap-offset word.

## Graph lowering

- `aten::mul.Tensor` and `aten::mul.out` use the `add` lowering and the
  `window.sum` executor. `Stage::combine` sets source 1 to multiply.
- A 1-channel operand (either argument) broadcasts into the other's channels
  when those fit one 8-channel block (lab04's mask times the 3 colour
  channels). The pass's channels are the wider operand's
  (`declare_add_channels`).
- Each source's prologue object uses that source's own channel count:
  `write_prologue_object` zeroes channels past it.
- An `out=` result (`mul.out`) publishes into its allocation
  (`publish_out_rows`).
- A pass's aliased output (`tanh.out` writing its out argument) now links as
  that pass's output (`from()` through `Dataflow::output`). This lets the
  product read the unary exports.
- `aten::sub.Tensor` / `aten::sub.out` (alpha 1, equal shapes) are the same
  pass as a plain sum: `negate_prologue` flips source 1's prologue scale and
  shift, and a + (-b) rounds once like torch (negation is exact). The
  subtrahend's prologue must be an identity for that. A subtrahend with a
  pending BatchNorm or activation (-act(z) is no affine of z), or an outside
  one (its lazy value may carry such a transform), uses the combine engine's
  subtract instead (operation 2): a - b in fp32, one rounding, also bit-equal
  (`run_combine_hw.py` `w - h`, `blend - target`).
- `run_combine_hw.py`: the broadcast and equal-shape products and two
  differences (both operands NPU passes; one from outside) are bit-equal to
  torch, with no pass skipped.

- Operations with a constant (`Stage::scalar`): `x + c`, `x * c`, `x / c`,
  `x - c` and `c - x` (`add.Tensor`, `mul`, `div`, `sub`), with c a scalar, a
  0-dim tensor or one bf16 value per channel (`[1, C, 1, 1]`, `[C, 1, 1]`).
  `c * x` and `c + x` take the constant as argument 0 (`scalar_tensor`).
  c may also be a uniform tensor of x's shape (`uniform_constant`): a 0-dim
  value expanded with stride 0, or an elementwise result of such values and
  scalars, as a mean's gradient `expand(g) / N`. The executor reads its first
  element only. TODO: the host node that makes it still fills every element;
  and the backward uses of such a constant (gradient times c) wait for
  backward combine passes (lab04's loss backward, plan file census).
  - Source 0 is x. `write_constant_prologue` sets its prologue to `x * scale
    + shift`, which rounds once like torch's single op (torch computes in
    float with the constant as float).
  - Source 1 is a ones tensor (cached per shape, packed through `host.rows`).
    The combine engine multiplies by it, which is exact for every value
    (-0, inf, NaN). A `0 * x + 1` constant from x would turn inf into NaN.
  - `constant_prologue` reads the constant at run time. It skips the pass
    when the op is no exact affine (a factor that is not bf16).
  - `x / c` uses the prologue's divide mode (`conv3x3w_kernel.cc` `divide`,
    fragment `divide`, stream key `_D`). torch computes
    `round_bf16(fl32(x / c))`. The host searches the fp32 values within 4 ulp
    of `1 / c` for an r with `bf16(fl32(x * r))` equal to that for every finite
    bf16 x (`exact_division.h`, cached per divisor), and writes r as three bf16
    pieces (`p1 + p2 + p3 = r`). The core accumulates `x * p1 + x * p2 + x * p3`
    in fp32, which rounds once, so it computes `fl32(x * r)`. Zero and
    infinite x take a separate path (the accumulator gives +0 for zeros, and
    `inf * 0` pieces are NaN). Every division pass carries the fragment,
    because the divisor is known only at execution. A divisor without such an
    r (0, inf, NaN, or none found) stays on the host. The NPU flushes subnormal
    inputs and partial products, so quotients below about 2^-110 differ from
    torch (TODO(number model), all NPU arithmetic). Tests:
    `test_exact_division.py` (pieces against torch for all bf16 x),
    `run_exact_division.py` (hardware, bit-equal).
  - `c - x`: x is argument 1, so `plan_inputs` swaps the sources and the
    planner places on x's grid.
  - An operand with a pending BatchNorm or activation stays on the host.
- A tensor divisor stays on the host (`div: not a constant divisor`). TODO: a
  divide in the combine kernel when a network needs it.
- A `[1, C, 1, 1]` constant is a 4-D grid too: it is the constant whenever
  its shape differs from the tensor operand's.
- A prologue object holds 8 copies of each 8-channel block's scales and
  shifts (`prologue_slot`): writing only the first 64 entries changes
  channels 0..7 alone, which 3-channel tests cannot see.
- `run_combine_hw.py` adds `(t + 1) / 2`, `1 - m`, `t * std + mean`
  (per-channel bf16 constants) and 64-channel `w * 0.5`, `w - w * 0.5`:
  bit-equal to torch, no pass skipped, and it plans one captured step to
  require all 11 forward elementwise ops on NPU passes (a host result is
  exact too).

- Unary exports of a sum or combine pass (one 64-channel plane): lab04's
  `clamp` of its blend. The planner links a whole `out=` result through its
  aliased write and reads the producer's channels from the input (an `out=`
  node lists no output). `run_combine_hw.py` clamps the blend and requires
  the clamp on an NPU unary pass. `build_window_exports_hw.py
  --prologue-sums` proves the prologue sum's exports on hardware (their own
  image: the conv image with the prologue exceeds the code limit).

## Mean (loss reduction)

- `pow(x, 2)` (x times x), `pow(x, 1)` and `-x` (x's prologue, scale 1 or -1,
  times ones) are `add` passes of the affine path.
- The lazy graph records forward loss ops after the backward (only
  `loss.item()` reads them). A backward elementwise op on the same grid may
  open an engine-less forward submission first. `plan_step` bans only the
  opener of a dropped submission, so the loss ops join the forward
  submission in the next pass (`run_unary_planner.py`).

- `aten::mean.` (no dtype) of a whole sum or combine pass output is a
  `mean` pass (planner_catalogue "mean", handler `window.mean`). The
  producer's stream option `stats` selects the `reduce` fragment (selector
  `reduce`, not `stats`): the stream sums each channel (`stats_group`, sum
  mode `rtp[RTP_MINNER] == 2`: the tile's two 64-pixel halves are separate
  pixel groups, origins as the prologue reads them). A 128-channel block has
  two planes: a group's tiles alternate them (`rtp[RTP_PWIN] = planes *
  sources`), plane p sums into channels 64 p. Each block's stream has its own
  S; the executor adds the blocks (`run_wide_mean_hw.py`: 128 and 256
  channels). The B buffer ends with the geometry object (a prologue identity
  object), S takes the per-core sums.
- `publish_mean_statistics` adds the channel sums and divides by the count
  in double, then rounds to bf16 once. torch adds in another order: the
  result is within 1 bf16 ulp (`run_combine_hw.py` checks a bf16 MSE).
- `reduce` is its own fragment so that images with sums and conv statistics
  but no mean keep their code: a whole-step image (`conv+max+sum+coef+copy`,
  `prologue+stats`) had 48 bytes of program memory left, and the transform's
  statistics call cost 240. Without `reduce`, `stats_group` compiles to the
  same code as before (`-DSUM_STATS` adds the sum origins) and the drain
  stays before the transform.
- Statistics and exports are exclusive per stream: a mean of a pass with
  unary exports, or a unary of an engine output with a mean, is unsupported and must fail by name.
- Hardware proof of the stream: `build_window_exports_hw.py --prologue-sums`
  adds a statistics variant of the prologue sum (C unchanged, sums exact).
- `aten::sum` with dtype float32 is the same pass (`Stage::total`): it
  publishes the channel sums' fp32 total, not divided. A flat perceptual
  loss's mean is the sum of its parts' fp32 sums (`flat_parts.inc`,
  `run_flat_parts_hw.py`).
- TODO: a mean finished on the NPU when a consumer other than the host
  reads it (the loss scalar is read by the host now).

- Signed zeros: scale-only operations (`x * c`, `x / c`, `-x`, the
  subtrahend's negation) use the shift -0, the exact additive identity.
  TODO: the prologue's accumulator (shift, mac `x * scale`, bf16) still
  gives +0 where torch gives -0: `-w` of a +0 conv output, and `x * 0` of
  every negative x (an earlier pass of `t * 0` ran on the host). Only the
  sign of a zero differs, and `run_combine_hw.py` accepts exactly that case
  for `-w` and `t * 0`. Revisit with the next prologue kernel change (copy
  the sign for zero results), or when a network reads a zero's sign: a
  kernel change rebuilds every cached image.

- `clone` needs no pass: `clone_xdna` makes the clone another lazy value of
  its source (no copy), and a consumer pass reads the source rows with their
  pending prologue. `run_combine_hw.py` requires clones of a conv output and
  of 64- and 128-channel `leaky_relu(bn(conv))` to equal their sources.
  A clone as a copy pass was tried and dropped: an extra pass, and it
  exposed that a BatchNorm output has two views. NPU consumers apply the
  coefficients in the prologue (bf16 scale), while the host-published value
  differs by about 1 bf16 ulp on 128 channels. TODO: one arithmetic for both
  views (revisit when a graph compares a BN output read on both sides).
  The planner follows a contiguous clone to its source (`from()` in
  `step_planner.inc`): lab04's residual `x + x_in` with `x_in = x.clone()`
  is the same skip sum as `x + x`, and autograd's in-place sum of the two
  gradients (`add_`) becomes the act backward's skip source when nothing else
  reads its buffer. In one chain the stem's BatchNorm then feeds two
  prologues (the next conv and the residual add): the forward executor runs
  one coefficient write per consumer, each in that consumer's layout, and
  the first saves the statistics (`coef` in `chain_executor.inc`).
  `run_clone_planner.py` and `run_clone_residual_hw.py` (bit-equal graph
  steps, every planned pass on the NPU, within 1 % of CPU fp32) cover it.
  TODO: an in-place skip sum as its own pass (rows written back into self).

TODO: the cost of the ones source (a second window read per tile), and a
two-op affine as one pass, are speed work for step 8.
