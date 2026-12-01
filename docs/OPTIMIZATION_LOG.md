# Optimization log: what was tried, what was kept, what was rejected

> October 2026 hybrid era. These measurements are historical; see the [current plan](../.pi/plans/main7-streaming-execution/plan.md) for current performance.

Target: `the style-transfer training script` (B40, 36x36, StyleNet(3,3,5) + VGG19 perceptual loss) on
the XDNA2 NPU, compared against **CPU BF16** (not FP32). Laptop, run-to-run noise ±5-8 %,
so decisions need >= 2 ABBA rounds (`benchmarks/style_app.py --quick --rounds 2`).
**Benchmark only on AC power**: on battery the CPU drops to ~1-2 GHz and CPU-bf16 became
842 ms/step instead of ~172 (`benchmarks/results/style_ab_battery_invalid_2026-10-10.json`).

Evidence column: file in `benchmarks/results/`, test in `tests/`, or a debug flag you can rerun.

## Progress (ms/step, CPU BF16 vs XDNA, AC)

| Stage | CPU | XDNA | Speed-up | Evidence |
|---|---|---|---|---|
| Starting point (old conv path) | ~233 | ~519 | 0.45x | project notes "Verified" |
| conv3x3w fwd + dX | 171 | ~166 | 1.03x | `style_conv3x3w_ac.json` |
| + NPU dW (bfp16) | 171.4 | 147.7 | 1.16x | `style_conv3x3w_dw_ac.json` |
| October round 3 | 175.6 | 147.2 | 1.19x | `style_round3_ac.json` |
| + pipelined piecewise dispatch | 171.8 | 128.8 | **1.33x** | `style_round4_ac.json` |

## Kept (with proof)

| Change | Why it works | Proof |
|---|---|---|
| Whole-array implicit-GEMM window conv (conv3x3w), bf16 x bfp16 weights | Reads each activation once, no im2col; ~1.2 % rel. error vs FP32 | `tests/run_conv3x3w_plain_hw.py`, `tests/run_conv3x3w_torch.py` |
| NPU dW with bfp16 operands (exact bf16 was 63 ms, bfp16 5.6 ms per pass) | AIE2P has no native exact-bf16 matmul (emulated ~16 MAC/cycle) | `tests/run_conv3x3w_dw_hw.py`; 300-step training gate `benchmarks/results/bfp16_gate*.log`: window gaps within ±0.5 % (one 1.4 % outlier) |
| Deferred dW: all NPU dWs run back to back at optimizer time | Avoids a fwd<->dW context switch per layer (~2.6 ms each) | measured with `ctxswitch.py` (scratch); research note `docs/research/xdna2_coherency_ctxswitch_dma.md` |
| dW reuses forward/dX packed inputs | Saves ~6.4 ms/step of repacking | phase profile (`XDNA_PROFILE_MAPPED_CPU=1`) |
| Fast `cat` / `upsample_nearest2d` (+backward) | upsample 5.6 -> 1.2 ms/step | `tests/run_fast_layout_ops.py` |
| Pipelined piecewise dispatch (<= 4 pieces, device sub-buffers, async start) | Host pack of piece i+1 / unpack of i-1 overlap NPU piece i | `style_round4_ac.json` |
| Dedicated, flushed NPU output buffers | NPU DMA is not cache coherent; dirty CPU lines in recycled buffers were written back over NPU results (1-70 % wrong first dW) | bug reproduced then fixed; research note |
| `posix_spawn` for compiler launches | `fork`/`std::system` marks pinned DMA pages copy-on-write | research note |
| SSE 8x8 transposes in pack/unpack | Fewer instructions; bit-exact | `tests/run_conv3x3w_pack.py` (pack 1.36 -> 1.33 ms standalone, unpack 0.42 -> 0.32 ms; in-situ pack 7.2 -> 6.2 ms/step, unpack unchanged) |
| `XDNA_CONV3X3W_TRACE=1` | Per-conv wait/pack/unpack/sync and per-pass dW times | used for the analysis below |

## Rejected or not worth it (with proof)

| Idea | Verdict | Proof |
|---|---|---|
| Updating mlir-aie / toolchain to dodge the NPU hang | Rejected (user preference); hangs were our design bugs | Root causes below |
| NPU writes channel-major output to make unpack a row copy | Not worth it | Host pack/unpack is memory-bound: `XDNA_HOST_THREADS` 6 vs 10 same, 20 is 2x worse; same bytes move either way; unpack reads cold (post-clflush) DRAM. Standalone unpack 0.3 ms/layer |
| One combined xclbin for fwd + dX + dW to remove context switches (~5 ms/step) | Not feasible | Firmware >= 6.12 switches contexts between any two xclbins (research note). dW needs 6x4 cores with a different dataflow vs the 8x4 forward design; two dataflows cannot share one xclbin and L1 |
| 64-wide-output (Cout <= 64) variant | Not worth it | Would be a separate xclbin -> extra context switches (> savings). dW tile mapping is fixed by column/row broadcast, not changeable via instruction stream. Estimated gain ~4 ms/step. Per-layer trace: conv11 fwd 4.5 ms, VGG 64->64 1.8 ms |
| Stride-2 convs (conv1/conv2) on the NPU via space-to-depth | Not worth it | Embedding 2x2 taps in a 3x3 kernel wastes 5x MACs: ~0.85 ms NPU vs ~1.07 ms CPU, before host overhead |
| More host threads for pack/unpack | Rejected | `XDNA_HOST_THREADS=20`: 288 ms/step; 6 ≈ 10 |
| `xrt::runlist` batching | Deferred | Open reliability reports (research note); dispatch overhead is ~0.15 ms |
| 10 resnet 9x9 convs: dedicated handling | Break-even only | Trace: 0.49 ms total per op, 0.32 ms NPU wait, ~0.15 ms compute; CPU 0.48 ms |
| Fixed-shape patch conv family (B40 256->128 @ 18/36, `XDNA_ENABLE_PATCH_CONV`) | **Removed** (see `docs/history/MODES_AUDIT.md`): shadowed by conv3x3w; as the only NPU conv family it ran style-transfer at 199 ms vs 191 ms with no NPU conv | `ab_patch` runs in `docs/history/MODES_AUDIT.md` |
| `XDNA_BO_ARENA_MB` sub-buffer arena | **Removed**: 0.09805 vs 0.10194 it/s | `docs/xdna-device-architecture.md` |
| `XDNA_LAZY_DECODER_VALUES` / `_DW` (virtual cat + upsample fed to the next conv) | **Removed**: no gain on `seg_full` (+2 % / +8 % step time, noise-level), large correctness surface | `docs/history/MODES_AUDIT.md` |

## Hang / correctness root causes (do not repeat)

- Chunk-switch hang: IRON `WorkerRuntimeBarrier.wait_for_value` needs a matching `release_with_value`, else later dispatches reuse stale RTPs (header of `conv3x3w.py`).
- Random hangs: shim DMA task queue depth is 4; more queued tasks per channel are silently dropped. One fill per group+column, `slots` <= 4.
- Shim taps must always have 4 entries; shim stride limit 2^20 words; aligned vector loads drop low address bits (`load_unaligned_v`).
- "NPU wedged after reboot" was a stale experimental xclbin used as health check; a TDR hang does not wedge the device.
- Shared packed-input buffer with stale borders across shapes: per-buffer shape tag with re-zeroing.

## Where the ~129 ms goes (AC, `PHASES=1 XDNA_PROFILE_MAPPED_CPU=1 split.py xdna`)

fwd ~49, bwd ~60, opt ~17 ms. NPU conv ops: forward ~24 ms (incl. host work), dX ~22 ms, dW ~12 ms
(per pass 2.2 ms; first pass after a switch ~2.5 ms vs 0.74 ms for the same shape). Context
## Open items

- Fusion stages after lazy pointwise values: see `docs/fusion-analysis.md`.

- Older NPU conv families still write outputs into recycled allocator memory (same coherency bug risk).
- `w.data.add_` does not bump the version counter (weight cache may go stale; optimizers are fine).
- Global `set_swap_module_params_on_conversion(True)` breaks LSTM `load_state_dict`; LSTM cell unoptimized (0.29x in model zoo).
- project venv still imports the old installed package; reinstall needs user approval.
- Re-run `benchmarks/model_zoo.py` for regressions with the new conv paths.

## Generalization work (2026-10-10, branch `conv3x3w-tiling`)

- **Width tiling** (images wider than 36 px): an image is cut into S vertical strips of <= 34 output
  columns, each packed as a virtual image with one real neighbour column per side; only the
  middle columns of each strip are valid. Host pack/unpack only: no new kernel, no new xclbin,
  streams stay keyed `(groups, wp, chunks)`. dW packs dY with zeroed halo columns. Proof:
  `tests/run_conv3x3w_pack.py` (bit-exact vs numpy, incl. group pieces and halo modes),
  `tests/run_conv3x3w_torch.py` (W = 37, 56, 64, 112, 224: fwd/dX/dW ~1 % vs FP32).
- **Shape sweep** (`benchmarks/conv_shape_sweep.py`, `results/conv_shape_sweep*.json`, 3 channel
  configs x 9 sizes x 13 batches, fwd+bwd vs CPU BF16): NPU wins at 31-36 px with batch >= 16
  (1.4-3.0x, 256->128 B100: 2.99x); loses at <= 18 px or batch <= 8. Wide images with 128+
  channels: 1.8-2.7x (48-112 px); 64-channel convs break-even or slower (half of the 128-wide
  output block is wasted). Max error 1.2 %, no hangs. Isolated tests include ~5 ms of dW
  context switching that real models amortize.
- **Coverage tool** `benchmarks/conv_coverage.py` (no hardware): fraction of conv MACs eligible per
  torchvision model, with and without tiling (VGG11@224 49 % -> 99 %, ResNet18@224 57 % -> 83 %).
- **Not covered**: 1x1 convs (52-91 % of MACs in ResNet50/MobileNet/EfficientNet), depthwise, stride-2,
  7x7. A 1x1 variant needs a tap-count parameter in the core loop and weight DMA (tap offsets are
  already runtime parameters), the most valuable next widening.
- Whole-model caveat: `vgg11_128` is dominated by its 130 M-parameter classifier/optimizer, so it
  is a poor conv benchmark.

## Universality round (2026-10-12): every model at least as fast as CPU BF16

Starting point (`zoo_round3_ac.json`, CPU first then XDNA): geomean **0.68x**, with only style-transfer
(1.59x) and the transformer (1.09x) faster than CPU, and the MLP at 0.33x and the LSTM at
0.26x. The losses came almost entirely from the host side, not from the NPU.

| Change | Why it works | Proof |
|---|---|---|
| Backward on the calling thread (`torch.autograd.set_multithreading_enabled(False)` in `register_xdna_device`) | PyTorch runs a non-CPU device's backward on its own worker thread with its own OpenMP pool; the forward pool's spinning threads compete with it | `a*2 .sum() .backward()` 131 -> 46 us (CPU 43); MLP 8.0 -> 3.8 ms (CPU 3.8), embedding 11.3 -> 5.9 (5.3), mobilenet 60 -> 49; style-transfer proxy neutral (95-100 ms both) |
| `model_zoo.py --rounds` (ABBA) and 24 warmup steps on both devices | The zoo ran CPU then XDNA, so XDNA always ran on a warmer chip: transformer 0.85x single-order vs 1.01x ABBA | `zoo_round4_ac.json` vs ABBA rerun |

Measured and not adopted:

| Idea | Verdict | Proof |
|---|---|---|
| `OMP_WAIT_POLICY=PASSIVE` instead of the thread fix | Rejected: slows the CPU itself | LSTM CPU 19.7 -> 31.8 ms, `a*2` bwd CPU 43 -> 103 us |
| Channels-last for the CPU baseline | Note, not a backend change | CPU BF16 with `channels_last`: UNet 57 -> 49, resnet18 53 -> 47, style-transfer proxy 155 -> 133 ms. |

### What the documentation offers for small shapes (not yet implemented)

NPU side, ranked by expected value:

1. **Reconfigure inside one hardware context** (`aiex.configure` blocks in a full-ELF runtime
   sequence; `mlir-aie/test/npu-xrt/reconfigure_loadpdi`, `..._persistent_memtile`,
   `ctrl_packet_reconfig*`). The fwd/dX and dW designs could live in one ELF and switch with a PDI
   load in the instruction stream instead of a firmware context switch (2.6 ms). The cost of
   that PDI load is unmeasured. It needs a NOOP microbenchmark before porting the conv runtime to the
   full-ELF flow (open bugs mlir-aie#3654/#3656, research note).
2. **`xrt::runlist` / command chains** (`test/npu-xrt/add_one_two_runlist`, driver
   `aie2_cmdlist_multi_execbuf`). It submits several dispatches with one ioctl and one wait. The
   fixed ~0.5 ms per op makes 9x9 / 4x4 convs break-even; chaining the convs of a block would
   amortize it.
3. **Small spatial sizes: im2col GEMM instead of the halo grid.** A 4x4 image becomes a 6x6
   padded grid (2.25x MACs) and still occupies a whole 2048-row group. Host im2col
   (K = 9*Cin) has no halo waste, and batch*H*W rows fill the 2048-row groups densely.
4. **1x1 convs** are plain GEMMs (52-91 % of MACs in ResNet50 / MobileNet / EfficientNet): a
   tap-count parameter in conv3x3w (tap offsets are already runtime parameters).


**Result** (`benchmarks/results/zoo_round5_ac.json`, ABBA, 2 rounds, AC): geomean **1.24x**, every model
>= 1.04x: resnet18 1.14, mobilenet_v3 1.04, unet 1.13, transformer 1.05, mlp 1.16, lstm 1.21,
conv1d_audio 1.18, conv_autoencoder 1.20, embedding 1.78, style_net 1.72. First losses are identical
to CPU. The real style-transfer script: 122.5-123.2 ms/step
vs CPU BF16 184 ms.

## 2026-10-12: modes cleanup (removals)

Removed after the audit in `docs/history/MODES_AUDIT.md`; the rows above keep their history.
Each removal is its own commit on the pruning branch (`9e1a5de..HEAD`):

- Fixed-shape patch conv family (`XDNA_ENABLE_PATCH_CONV`, `XDNA_PATCH_CONV_ARTIFACT_DIR`, `XDNA_CONV_OUTPUT_NCHW`); the `conv3x3_patch40_128` artifacts.
- Full-frame NPU dW experiment (`XDNA_ENABLE_EXPERIMENTAL_FULLFRAME_DW`, `XDNA_FULLFRAME_DW_ARTIFACT_DIR`); no artifact existed.
- BO sub-buffer arena and tensor BO flag (`XDNA_BO_ARENA_MB`, `XDNA_TENSOR_BO_FLAG`).
- Lazy decoder values (`XDNA_LAZY_DECODER_VALUES`, `XDNA_LAZY_DECODER_DW`), virtual values, fused cat2+upsample2 forward; their two tests.
- Shadowed legacy full-frame streams (res146 / dX292 / dX584 of the legacy family), `configure_fast_dx584` and the `XDNA_ENABLE_FAST_DX584` / `XDNA_FAST_DX584_ARTIFACT_DIR` aliases; the `XDNA_FULLFRAME_TM` environment channel (tile M is now passed as an argument).
- Unused C pack entry points in `conv_pack.cpp`.

## 2026-10-13: early start of the NPU weight gradients

Timeline. In the profiled style-transfer step (126 ms) the last NPU dX call ends at 81 ms. The
CPU then works alone for 31 ms (five 9x9 residual blocks and the encoder convolutions)
while the NPU idles. The six dW passes (11.9 ms) started only at the optimizer, at 112 ms.

Change. The NPU dW passes are still deferred, but they can now start earlier. Once two
training steps show the same number K of NPU dX calls in backward, a helper thread
starts the deferred dW passes right after the K-th dX call of the following steps. They
run while the CPU finishes backward. A reader still waits for its gradient, and runs the
job itself if the helper has not started it. The first two steps, and models whose dX
count per step is unstable, keep the lazy behaviour. `XDNA_ASYNC_DW=0` turns the feature
off. The default is on.

Measurement. Ryzen AI 9 365 on AC power. style-transfer training step: StyleNet(3,3,5),
batch 40, 36x36, BF16, Adam, 10 CPU threads. Four runs per setting, in ABBA order, on the
same tree. Both settings give the same loss (22.9).

| Setting | Run 1 | Run 2 | Run 3 | Run 4 | Mean |
|---|---|---|---|---|---|
| `XDNA_ASYNC_DW=0` (ms) | 124.3 | 120.3 | 119.9 | 125.7 | 122.6 |
| `XDNA_ASYNC_DW=1` (ms) | 113.3 | 108.9 | 110.6 | 109.3 | 110.5 |

The step is about 10 percent faster with the feature on.

Limits. The feature helps only when backward has CPU work after the last NPU dX call.
If the learned K is wrong, because the structure changed, the early start can overlap
with later NPU dX calls. That costs hardware-context switches, but the results stay
identical. The test is `tests/run_async_dw.py`. With gradient accumulation or several
optimizers, the dX count may never stabilise, and the feature then stays lazy. A process
that exits while a started dW is running is not handled specially. That window is a few
milliseconds after backward.

Candidates not done. Running the target-image VGG forward during the forward NPU waits
can save at most 5.6 ms, and only while the host is blocked. Overlapping the target and
prediction VGG passes gains about 0, because both use the same CPU cores. Both were
measured as small or zero, so they were not implemented.
