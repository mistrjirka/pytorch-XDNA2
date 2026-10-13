# Training regions: frozen-VGG perceptual loss pilot (branch `bfp-input`, 2026-10-13)

Status: working, tested, opt-in.  Not on main.

## What it is

`xdna_train/regions.py` runs the pattern "frozen conv/relu/maxpool prefix, mean
squared error on selected taps" as one autograd node (`frozen_feature_mse`).
Eager PyTorch clones each tap, concatenates, subtracts, squares, means, and runs
the matching backward over the 16.6 MB concatenation.  The region never builds the
clones or the concatenation: native fused kernels (`_native/region_kernels.cpp`)
do the tap reduction, tap gradient, ReLU backward and 2x2 max-pool forward/backward
in one pass each.  The convolutions still go through the normal backend.

Opt in: `regions.fuse_perceptual_loss(loss_module)` (duck-typed on `perceptual_vgg.model.features`,
`.feature_layers`, `.norm`).  Eligibility is semantic (op types, bf16, XDNA device, frozen weights,
x requires grad); otherwise the module's own method runs.  `XDNA_REGIONS=0` disables.

Contract, numerics and saved state are in the module docstring.  Nothing is NIS or
B40 specific; the NIS adapter lives in `benchmarks/step_timeline.py --fuse-loss`
and `benchmarks/loss_curve_compare.py --fuse-loss`.

## Measurements (AC, mode 2, 10 threads, synthetic NIS-shaped probe, wall time unprofiled)

| Variant | Step ms (median of paired runs) |
|---|---|
| eager loss | 106.5 (first ABBA x6), 109.0 (second, noisy: 103-122) |
| fused loss, backend cost model places convs | 94.5, 93.4 |
| fused loss, measured per-conv placement | 92.9 (within noise of the line above) |

Every fused run beat its neighbouring eager run in both comparisons.  Loss forward
span dropped 24.6 -> 13.6 ms in the profiled trace.

Kernel timings at the tap size (3.3M bf16 elements, 10 threads): tap error sum 0.06 ms,
relu+maxpool 1.1 ms (torch max_pool2d alone 2.3), relu backward + tap 0.25, max-pool backward
0.10 (was 1.8 before restructuring), add-tap 0.2.  The earlier versions were scalar:
GCC would not vectorize loops with short-circuit NaN tests, `if` argmax chains, an early
return in the rounding helper, or float compares under trapping-math (see the notes in
`region_kernels.cpp`).  The forward pool row kernel now has an AVX2 intrinsics path (runtime-dispatched, scalar fallback for
odd widths): relu+maxpool 1.1 -> 0.18 ms at 40x64x36x36 (torch max_pool2d 1.9).  Full step after the change:
fused median 90.7 ms (88.7-95.2, 4 runs) vs eager 104.8 ms; the pool's own share (~1-2 ms) is not separable from noise.

Placement of the region's own convolutions (`XDNA_REGION_PLACEMENT=measure|cost|npu|cpu`):
in isolation the NPU saves 0.6-0.8 ms per call on 64->64@36 and 64->128@18 (fwd and dX);
the 3-channel first conv is faster on CPU (0.3 vs 1.3 ms).  B80 (target+generated batched)
does not help.  The placer picks accordingly (NPU for those two), but the full-step gain over
the cost model is not distinguishable from noise, so the default stays measure only because
it is harmless; do not quote it as a win.

## Training-quality check

`benchmarks/loss_curve_compare.py`, real NIS patches, 400 steps, same seeds and data order:
two eager runs are bit-identical (loss per step); the fused curve is within 0.1% in every
40-step window (32.806 vs 32.837 ... 11.223 vs 11.213 final window).  First losses equal.
This is a short run, not a convergence study.

## Not done

- Real-data end-to-end timing on the actual application loop (scheduler/logging/validation).
- Target features early (while the generator runs), NPU-resident chain (needs a layout that
  keeps relu/pool/taps on device; all VGG intermediates are loss taps, so residency alone saves nothing here).
- Prewarming of the NPU program switch: separate opt-in experiment, not started.

## Next target measured: the residual stack (5 blocks, 128ch @ 9x9, B40), mode 2

In isolation (fwd, bwd): 6.4 + 13.7 = **20 ms** of the ~94 ms step.  Profile of the stack: oneDNN
convolution 5.0 fwd + 11.9 bwd; BatchNorm, LeakyReLU, add and copies together ~2.5 ms.
- A host-fused BN/activation region would save at most ~2 ms here (elementwise is negligible).
  The cost is the convolutions: 30 conv-equivalents x 0.96 GFLOP at ~1.4 TFLOPS on the CPU.
- Forcing these convs onto the NPU one by one (XDNA_CONV3X3W_FORCE=1): forward 5.8 ms (-0.5),
  backward 26.7 ms (+13): ~0.4 ms per NPU forward call is mostly dispatch/pack/unpack, and the
  backward per-conv NPU dX + CPU dW is slower than one fused oneDNN backward call.
- So the 20 ms is only reachable with a different execution model: the whole block resident on the
  NPU (the [40,128,81] activation is 0.83 MB and fits in the ~4 MiB memory tiles, BN statistics are
  over only 3240 values per channel), i.e. conv -> BN -> LeakyReLU -> conv -> BN -> add in one
  dispatch, forward and backward.  That needs BatchNorm and activation kernels on the NPU
  (research agent report: docs/research/bn-npu-notes/) and is the large project, not a quick win.

## Fused training BatchNorm + LeakyReLU (`regions.fuse_norm_activation`, 2026-10-13)

Explicit pairing API in the style of `torch.ao.quantization.fuse_modules`: the caller declares that the
activation is applied directly to the norm output.  A module walk cannot know that: in MyNet's `ResNetBlock`
`norm2` goes through an add before the activation, and a blind pairing would apply LeakyReLU twice (slope
0.2 twice is not 0.2).  The NIS declarations live in `benchmarks/nis_adapters.py` (norm in ConvBlock /
UpsampleConvBlock, `norm1` in ResNetBlock; the shared `relu` module is safe because it only passes through
tensors the fused norm produced).  Both modules keep parameters, buffers and state_dict keys.

Native kernels (`region_kernels.cpp`): per-(n,c) plane mean and sum of squared deviations in fp32, planes merged
per channel in double (Chan), one apply pass with the activation, running-stat update (momentum, unbiased
variance) in the same call; backward = one reduction pass (dbias, dweight with the activation mask `y > 0`)
and one dx pass.  Eligibility: training mode, affine, tracked statistics with a float momentum, bf16
contiguous NCHW on XDNA, more than one value per channel, and at least 4 MB per tensor
(`XDNA_REGION_NORM_ACT_MIN_BYTES`); everything else runs the eager pair unchanged.

Accuracy (`tests/run_regions_bn.py`, 7 shapes, 3 steps each, vs an fp32 CPU reference): the fused pair is closer to
fp32 than the eager bf16 pair on output, input / weight / bias gradients and both running statistics in every case
(e.g. 40x64x36x36: dx 0.0149 vs 0.0181, dW 0.0089 vs 0.0138).

Speed (microbenchmark, reliable): fwd+bwd, eager -> fused: 13.3 MB tensor 3.46 -> 2.29 ms, 6.6 MB 1.18 -> 0.82 ms; 3.3 MB and
smaller: no gain (0.40 -> 0.43, 0.15 -> 0.14), hence the size threshold.  Profile (clean, cooled): BatchNorm +
activation 9.9 ms of host time eager -> ~1.2 ms, with the fused op itself ~7 ms, net -3 to -5 ms op time.  Full
step (wall): NOT established.  My pairs suggested -1 to -3 ms, but they needed outliers dropped (the machine throttles
after a few minutes of back-to-back runs) and an external audit of the same configuration (loss-only 93.5 / 96.2 ms vs
loss+BN 108.5 / 92.3 ms, nothing discarded) could not separate the two; run-to-run variation of identical runs is larger
than the claimed gain.  What is solid: the microbenchmark gain on the two largest layers (~1.2 + 0.4 ms) and the
op-time profile.  Do not count the BN fusion as a confirmed full-step gain.  It is also far below the 6-8 ms I
estimated: eager BatchNorm on the large tensors is already vectorised, and only the two 36x36 128-channel layers
have enough bytes to gain.

Training check (400 real-patch steps, loss + BN fused vs eager): windows within +-1% (first window +0.5%, last
-0.9%), same trend; the fused arithmetic rounds differently so the curves are not bit-equal.

Backend bug found and fixed on the way: eager `batch_norm` (forward and backward) on a non-contiguous bf16 XDNA
input (e.g. a transposed view) returned wrong, run-to-run varying results (6-75% error vs CPU).  The handlers passed
a strided CPU alias to PyTorch's `native_batch_norm[_backward]_out`, which picks its memory format from the strides
and mis-indexes a permuted view.  Such inputs are now made contiguous first (`batch_norm_layout_safe`); test in
`run_regions_bn.py`.

## Contract bugs found by an external audit (fixed 2026-10-14, `tests/run_regions_contract.py`)

All five reproduced before the fix:
- `copy.deepcopy` of a model with a fused norm/activation pair, or of a fused loss, kept using the ORIGINAL module's
  parameters (the wrappers were closures over the original): the copy's batch counter did not move, the original got
  the weight gradient, and a copied loss with zeroed feature weights still returned 0.17.  The wrappers are now module
  level functions bound with `types.MethodType` (deepcopy rebinds them to the copy) and read everything from `self`.
  Paired modules must be copied together (the pairing is stored on the norm).
- Feature weights that became trainable after `fuse_perceptual_loss` silently lost their gradients.  Eligibility is
  re-checked on every call (conv weights / biases must not require grad) and the chain is rebuilt if the layers or
  weights were replaced; otherwise the module's own method runs.
- The "already activated" mark was never consumed, so a second `act(y)` on the activated tensor was skipped (15.7%
  error).  The mark now covers exactly one activation call.
- A changed `negative_slope` was ignored on the fused path (27% error); it is read on every call.

Not changed (documented): pickling a whole fused module with `torch.save(model)` is not supported (bound methods in
the instance dict); save `state_dict()` instead.

## Using the fusions in the real NIS script

The unchanged coursework `style_transfer.py` defaults to CPU and calls neither adapter; the benchmarks switch them on
explicitly.  After `model.to('xdna', bf16)` and building the loss on XDNA the script would need, for example:

    from xdna_train import regions
    regions.fuse_perceptual_loss(loss_fn)            # loss_fn = ImageGenLoss(...) on xdna
    sys.path.insert(0, '<repo>/benchmarks'); from nis_adapters import fuse_nis_norm_act
    fuse_nis_norm_act(model)                         # optional; gain not established

## Host packing/unpacking experiment (2026-10-14)

Per-call trace of the current step (fused loss, mode 2): host pack ~11-12 ms + unpack ~8 ms per step over 12 NPU conv
calls (largest: forward upconv1 pack 3.0, conv11 pack 2.6, dX conv11 unpack 1.8-2.0, dX upconv1 pack 1.5 / unpack 2.0-2.3).

Findings:
- The strip unpack scatters one image row at a time (72-byte writes into 128 planes, destination lines read for
  ownership).  A standalone, cache-cold harness (cycling buffers larger than L3) showed 0.72-0.75 ms per 128-channel
  block (39 GB/s combined, ~57 GB/s counting the read-for-ownership); a hot loop (99 GB/s) hides this, so benchmark cold.
- A tiled variant (work item = image x 32 channels, transposed into a cache-resident buffer, then streaming stores of
  whole plane segments) ran 0.39-0.45 ms cold (1.7-1.9x), bit-exact against a numpy reference over 66 random piece
  layouts at 1/4/10 threads and now in `tests/run_conv3x3w_pack.py` (pieces that start mid-row / mid-image included).
- First integration was SLOWER in the step (unpack 14.3 vs 7.7 ms): the runtime unpacks in several pixel-group pieces and my
  loop iterated over all images with a static schedule, leaving most threads idle.  Restricting the loop to the images of the
  piece fixed that.
- In place the gain is far smaller than the cold benchmark: per call -34% (dX 256ch), -20% (a forward), 0% (dX 195ch, whose
  last 3-channel group takes the scalar path); step unpack 8.0-8.5 -> 7.4-8.2 ms.  Paired full-step A/B (6 pairs, thermal
  outliers included, the machine ran at 88-90 C): paired differences +0.3 +2.0 -1.6 -2.6 0.0 ms (+ one 26.7 ms throttling
  outlier), median +0.15 ms: no detectable step gain.  So `XDNA_UNPACK_TILED=1` is opt-in, default off.
- Reading: while a conv runs, the NPU's DMA streams ~46 GB/s through the same DRAM, so host pack/unpack are bandwidth-
  limited in the overlapped phases; making the kernels faster in isolation does not help, only moving fewer bytes does.
  That supports the layout-resident / fewer-conversions direction over more pack/unpack polishing.
- Channels-last on the residual stack (xdna or CPU): 20.25 -> 19.06 ms; oneDNN is not held back by the layout, not pursued.
