# Local baseline: current backend vs the proposed architecture (measured 2026-10-27)

Source: repository `/home/jirka/programy/torch-xdna2-packed` (branch `feat/packed-layout`, HEAD 7043ec6), lab04 GAN training (MyNet + VGG perceptual loss, B64, 64x64, bf16), power-saver profile. These are local measurements, not web sources.

## Measured step breakdown (torch.profiler, 3 steps, 376-419 ms per step; values per step)

| Item | ms per step | Note |
|---|---|---|
| Forward conv calls (`convolution_overrideable`, 27 calls) | ~98 | of which host pack ~50, NPU wait ~22, unpack+sync ~25 (conv trace) |
| Backward conv calls (`convolution_backward_overrideable` + CPU `convolution_backward`) | ~102 | NPU dX wait ~41, sync ~8, pack ~4; rest CPU convs (3->64 stem, 1x1) and entry overhead |
| `_fused_adam_` (optimizer) | ~50 | mostly waiting for the deferred, batched dW program (dW NPU ~66 ms of passes) |
| `leaky_relu_backward` (20 calls) | ~32 | CPU, full tensors |
| `native_batch_norm_backward` (22 calls) | ~24 self, ~38 total | CPU, needs saved x |
| `add_` (92 calls) + `add` | ~34 | gradient accumulation (skip connections), CPU |
| `mean`, `threshold_backward`, `upsample_nearest2d_backward`, pool fwd/bwd, copies | ~30 | CPU |

Rough split: NPU busy ~150 ms of ~380 ms. Host time between NPU engines (packs, syncs, CPU elementwise backward, BN backward, grad adds, CPU convs, autograd/Python) is ~2/3 of the step.

## Mapping of the proposal to the current design

| Proposal element | Current state |
|---|---|
| Engine + prologue + epilogue per stage | Exists for conv3x3: one core binary with RTP-selected bricks: prologue (BN apply + activation of the input), epilogue (activation backward + per-channel sums in dX), materialize, multi-source input, stride-2 tap classes. Core .text 14.1 KB of 16 KB. |
| Several stages per NPU program | Not done. Every conv layer is a separate host dispatch (~0.1-0.2 ms fixed). Host runs CPU ops between stages. |
| Program switch only when needed, ~2.5 ms | Measured: hw_context switch between xclbins ~2.6 ms. Applied already: dW is a separate xclbin, all dW passes batched after the last dX so only one switch per step. |
| Graph-aware compile | Not done. Runtime lazy recording with small lookahead; per-shape instruction streams cached; layout choice local per op (measured direct-vs-packed choice). |
| Non-conv engines (normalization, elementwise, reductions, optimizer) on NPU | Not done: BN stats, BN backward, activation backward (except epilogue cases), gradient adds, pooling, upsample, loss, Adam all on CPU. |
| Normalization may be its own engine | Confirmed locally: fusing BN backward into the consumer dX (P6) was correct but 27 % slower (521 vs 411 ms): a two-input conv stream reduced groups in flight; host pass cost only ~0.8 ms per layer. |
| Epilogue "save in other layout" | Proven in a spike 2026-10-27: upsample-fold conv writes its output with a chained shim BD pattern straight into the standard big-grid layout. BD budget (16 per shim tile) and the task queue depth (4) are the limits. |

## Known hardware/tool limits (local)

- 8 columns x 4 cores, 64 KB data and 16 KB program memory per core; memtile per column; shim 16 BDs per tile, task queue depth 4.
- DDR not coherent: CPU access to NPU buffers costs clflush syncs (~15 us/MB).
- Firmware >= 6.12 gives every hw_context all columns (temporal sharing only): two xclbins always switch.
- Conv kernel is data-movement / conversion bound (no-op core kernel = 64 % of real time); fewer MACs (2.25x in the upsample fold) did not reduce NPU time.

## Core requirement stated by the user (2026-10-27)

- Inside one NPU program there is intended to be NO host pack and NO host unpack between engines. Stage N writes its output in DDR in the layout stage N+1 reads directly (through stage N's epilogue write pattern or stage N+1's prologue read pattern). The host does not touch intermediates between stages.
- Consequence: the CPU does not read intermediates => no clflush syncs between stages either. Host involvement only at program boundaries (and ideally not even there, if the next program reads the same layout).
- Current gap: forward packs ~50 ms per step, unpack+sync ~25 ms forward and ~8 ms backward, plus every CPU op between convs forces a host read of NPU output.
- The report must evaluate the proposal against this requirement: which engine pairs can share one layout, which need a layout-changing epilogue/prologue, and where the DMA limits (16 BDs per shim tile, queue depth 4, 4-D patterns) make a direct layout handoff hard.
