# Combine engine

The combine engine runs elementwise products on the NPU (plan step 4b). It is
the sum engine's loop (n window sources folded into one output tile) with an
operation and a channel broadcast per source.

## Kernel

- `combine_half` (`conv3x3w_kernel.cc`, `COMBINE_ONLY`) is a separate symbol.
  `materialize_half` keeps its exact code (verified by disassembly), so no
  image without a combine changes.
- Byte j of the `ops` argument is source j's mode (sources 4 and later use 0):
  - bits 0-1: 0 add, 1 multiply. Source 0 always copies.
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
  channels). The stage's channels are the wider operand's
  (`declare_add_channels`).
- Each source's prologue object uses that source's own channel count:
  `write_prologue_object` zeroes channels past it.
- An `out=` result (`mul.out`) publishes into its allocation
  (`publish_out_rows`).
- A stage's aliased output (`tanh.out` writing its out argument) now links as
  that stage's output (`from()` through `Dataflow::output`). This lets the
  product read the unary exports.
- `aten::sub.Tensor` / `aten::sub.out` (alpha 1, equal shapes) are the same
  stage as a plain sum: `negate_prologue` flips source 1's prologue scale and
  shift, and a + (-b) rounds once like torch (negation is exact). The
  subtrahend's prologue must be an identity: a BatchNorm or activation
  subtrahend stays on the host (planner), a pending transform skips the
  submission (executor).
- `run_combine_hw.py`: the broadcast and equal-shape products and two
  differences (both operands NPU stages; one from outside) are bit-equal to
  torch, with no stage skipped.

TODO: scalar operands (a materialize prologue: x + c, x * c, x / 2^k, c - x,
each one rounding like torch) and a two-op affine (x * s + t is two roundings
in torch: two stages). Revisit with lab04's denormalize and loss pieces.
