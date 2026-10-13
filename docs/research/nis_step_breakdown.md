# NIS training step: where the 108 ms go (branch `bfp-input`, 2026-10-13)

Baseline for the offload plan (handoff removal vs. CPU-tail offload).  One
steady-state step, mode 2 (`XDNA_NPU_MODE=2`, `XDNA_CONV3X3W_SYNC_BUILD=1`), B40
36x36, MyNet(3,3,5) + VGG19/L1 loss, BF16, 10 threads, AC.  Wall 107.8 ms
unprofiled; the profiled step below is 110 ms, so the shares are representative.

**Measure with `XDNA_NPU_MODE=2` pinned.**  Without it the step autotuner may
still be sampling or sit on CPU-only mode, the NPU convs silently never run (no
`TRACE` lines, 158-189 ms steps) and every per-op profile is of the CPU fallback.

Reproduce: `benchmarks/step_timeline.py <out.json>` (chrome trace of one step),
then `benchmarks/step_timeline_buckets.py <out.json> <loss_start_ms> <bwd_start_ms>`
(phase boundaries are read off the trace: first VGG conv, `PowBackward`).

## Main-thread wall time by kind of work (ms, exclusive time)

| | generator fwd | VGG loss fwd | backward | total |
|---|---|---|---|---|
| CPU convs (oneDNN) | 8.8 | 7.6 | 26.1 | **42.5** |
| NPU conv calls (host side: pack, wait, unpack, dispatch) | 14.1 | - | 11.0 | **25.1** |
| other elementwise / autograd / loss math | 1.4 | 3.8 | 6.9 | 12.1 |
| copies | 0.7 | 2.4 | 3.2 | 6.3 |
| BatchNorm | 2.4 | - | 3.9 | 6.2 |
| cat / resize | 2.5 | 1.8 | 1.2 | 5.5 |
| max-pool | - | 3.7 | 0.3 | 4.0 |
| activation | 1.4 | 0.1 | 2.4 | 3.9 |
| optimizer | - | - | 1.0 | 1.0 |
| **total** | 31.3 | 19.3 | 56.0 | 106.6 |

## CPU convs by layer (42.5 ms)

| layer | ms | note |
|---|---|---|
| residual 128->128 @9x9, 10 convs | 5.3 fwd + 13.0 bwd = **18.3** | 0.5 ms fwd, 0.65 ms per bwd call; ~1 TFLOPS |
| VGG prefix (3->64, 64->64 @36, 64->128 @18), target + generated | ~8.5 fwd + ~4 bwd | dX only, frozen weights |
| encoder stride-2 64->128 @36 | 1.3 fwd + 5.2 bwd | |
| other encoder / 128->128 @18, final 1x1 | ~4 | |

## NPU conv calls (trace, per call)

pack 8.9 ms + unpack 6.4 ms + wait 4.4 ms + sync 1.4 ms over 6 calls (3 fwd, 3
dX).  The one large wait (3.16 ms, first forward conv, 18x18) is the hardware
context switch away from the dW program; the other five waits are 0.14-0.35 ms.
dW (async, helper thread, off the main thread): 14.8 ms of NPU run+sync time per
step, hidden under the 26 ms residual/encoder backward tail.

## Reading

- The NPU is not the bottleneck: it works ~20 of 108 ms.  Host conversions around it
  (15 ms) cost 10x its waiting.
- Largest addressable blocks: CPU convs 42.5 (residual 18, VGG ~13, encoder ~8),
  NPU-call host overhead 25, BN+activation+cat/resize 15.6.
- Residual 9x9 convs are overhead-bound on the NPU per call (~0.05 ms compute
  against ~0.5 ms dispatch + conversions); a win needs the whole block to stay in
  one layout, which also needs BN on the device.
- Cheap and verified: pre-trigger the context switch (3.2 ms, ~3% of the step).
