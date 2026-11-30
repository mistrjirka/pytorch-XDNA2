# MAIN7 item C: streaming engines (C1–C4), implementation plan

Status: **pre-recompile implementation in progress.** C1–C4 name the workstreams; P0–P5, R and H name implementation/build/verification milestones. See §9 for current status.
Parent plan: `.pi/plans/main7-streaming-execution/plan.md` (approved 2026-11-21). Item C runs after A and B1–B3 and before the final crossing closure.
Planner scope: read-only. No builds, NPU jobs or `xdna_train` imports were run. Line numbers refer to the dirty `feat/packed-layout` tree as read on 2026-11-21.

## 0. Binding inputs (not reopened here)

- **The engine is general.** Any PyTorch network, faster and more efficient than the CPU, with every op on the NPU, and no stalls from host transitions or data preparation. The zoo and labs are benchmarks only: no shape-, model- or network-specific tuning (plan.md Goal; architecture 013, 017).
- **Approved dense design** (engine-catalogue 042 part-02:6-12, user 2026-10-30):
  - Linear is a 1×1 conv over a B-pixel grid on the conv (window-matmul) engine, using fold/unfold.
  - Bias is the ones chunk.
  - dX is a 1×1 conv with Wᵀ.
  - dW uses the dW program's "1×1 column map".
  - Losses run on a data-configured rows engine: a pointwise op list plus row reductions.
  - Code overflow is a Case A split.
- **Execution model rules:**
  - 025: no attached fragment turns into a separate full-tensor pass. Reuse working loops.
  - 027: no trimming. Missing support is unfinished work. Every program boundary states its reason.
  - 018: data-configured engines are not shortcuts. CPU execution of an unsupported op is allowed only when it is reported as missing coverage.
- **Numerics:** strict tolerances stay as they are. `tests/npu_tolerance.py:24` requires `rel(got,fp32) ≤ 3·rel(bf16_cpu,fp32) + 2⁻⁵`, and several fixtures are exact.
- **One `_designs` recompile batch** (about 2–2.5 h). It runs after all `_designs` edits land and is frozen during hardware runs (memory note 2026-11-20).

## 1. Evidence summary (what exists, what is wrong)

| Area | Today | Evidence |
|---|---|---|
| Linear routes (three) | (a) `dense_layers._linear`: [B,K] → `torch.convolution` 1×1 on [B,K,1,1], so the conv engine plus `convolution_backward`. (b) `pixel_linear`: an image flatten with pixels > 1, padded K ≤ 4096 and O ≤ 2048, as fold + 1×1 conv stage. (c) `image_linear`: everything larger (VGG 25088→4096), tiled through the conv3x3w_dw centre tap. | `xdna_train/dense_layers.py:1-14,31-47`; `pixel_linear.py:64-104`; `image_linear.py:5-19,48-52` |
| Width cap | Stage channels ≤ 4096 (`TODO(D1): VGG's 25088-wide classifier input`) | `_native/step_planner.inc:492-496` |
| image_linear cost | One `conv3x3w_dw` action per 64×128×128 tile; `*9+4` centre-tap extraction; per-element gather/stitch flushes every 8192 lanes | `_native/image_linear_execution.inc:290,308,345-355`; `image_linear.h:134` |
| image_linear numerics (current verified path) | bfp16ebs8 operands, FP32 L1 accumulation over the whole reduction inside one action, single narrowing | `_designs/conv3x3w_dw_kernel.cc:1-15,33-80`; notes 2026-11-18:60 ("FP32 accumulation, fixtures discriminate BF16 partial rounds") |
| Conv engine numerics | bfp16ebs8 operands. **The accumulator is reloaded from and stored back to BF16 C on every 64-channel tap call** (a "BF16 running sum") | `_designs/conv3x3w.py:15`; `conv3x3w_kernel.cc:130-133,160-163` |
| Conv core data memory | Full: window 24.75 KB + B 2×9 KB + C 16 KB + stack + scratch | `conv3x3w.py:172-175,1376-1380` |
| Bias as ones chunk (forward) | Exists: `ones_rows` (channel 0 = 1) read through the centre tap | `_native/chain_executor.inc:826-845`; 041 part-01:43 |
| Fold / unfold | DMA-only. Fold: one row per sample at padded pixel 9b+4 (wp 3), pixel-major columns. Unfold: inverse broadcast, 4 at a time. H ≤ 64 | `conv3x3w.py:115-129,590-602` |
| 1×1 dX packing | A transposed 1×1 uses the 3×3 D packing: 9–10 slots per chunk with the weight at tap 4, so 9× compute and object bytes | `_native/pixel_linear.h:27-32`; `_designs/flat_weight_pack.py:54-58` |
| dW for 1×1 / Linear | Centre tap of the 3×3 dW (`Center`, `PixelFlat`). A core owns [3 dx][64 ci][32 co], FP32 over all pixels. Inputs ≤ 64 chunks (4096) and outputs ≤ 32 chunks (2048). **One stream per (ci pass, co pass)** | `_native/dw_stream.h:16-33,165-185`; `dw_execution.h:21-90`; `dw_operand_geometry.h:63-100` |
| Conv bias gradient | A widen → fold → fold… → narrow tree on the `float_loss` engine: ≤16 tasks per stage, 4 submissions per stage, reading published dY rows | `_native/conv_bias_plan.h:5,30-100`; `conv_bias_execution.inc:39,52-75` |
| Channel-sum epilogue | `TileEpilogue` sums Σgv and Σgv·x of **the stage's own output tile** in FP32 (exact BF16 widen), into per-core partials `est`. Only the BN coef stage combines them | `_designs/window_fragments.py:45-77,112-117`; `conv3x3w_kernel.cc:585-615` |
| Reductions | Gradient norm, BF16 MSE, Float mean and adaptive are trees or sequential carries of 128-value frames with ≤16 tasks per dispatch | `gradient_norm.h:105`; `bf16_mse_plan.h`; `float_loss_plan.h:100,126`; `fp32_fold.h` |
| Dedicated engine loops | `range_(parameters[0])` in-core. Shim side is one BD of `tasks·4096` B. `tasks ≤ 16` is a self-imposed check; `finite_slots` already repeats rings (≤255) | `_designs/float_loss.py:18,55-58,64-77`; `float_ce.py:16`; `adaptive_pool.py:18`; `split_transfers.py:16-32` |
| Float CE | One chunk (`n1`, `--tasks 1`) per row; rows ≤ 4096; **classes ≤ 128** | `_native/float_ce_plan.h:28-32` |
| Adaptive pool | gather → compute → stitch triple per 16 work items; terms ≤ 64 | `_native/adaptive_pool.h:5,52-53,95-96`; `adaptive_pool_execution.inc:62-77` |
| Copy mover | `copy_bytes`: shim → memtile → shim with `retire_drained` after **every** copy | `_designs/parameter_pack.py:203-222` |
| DMA primitives available | `configure(... repeat_count ≤255)`, ND dims (≤4, 4th = repeat only for unchained BDs), `configure_ring`/`queue_ring` standing rings (memtile/core), `retire_sources` | `_designs/dma_program.py:52-59,97-155,182-200`; `window_stream.py:259-291` |
| Code size (current compiler `e466ad34…`, `program.resources.json`) | `conv` alone 2816 B; `conv+prologue` 6736; `dw` 2128; `float_loss` 7536; `parameter_pack` 8048; `adam+pack` 8544; `coef` 5744; fullest window program `conv+sum+combine+coef+copy--prologue+stats` **16320/16384**; `conv--epilogue + parameter_pack` 14848 | `~/.cache/torch-xdna2/programs/e466ad349029db28/*/program.resources.json` (max `code_end` per request) |
| Structural harness (A) | `tests/check_structural_cost.{py,cpp}`, `tests/test_executor_cost.py` (untracked, A in progress); modes include linear-fwd/dx/dw, conv-bias, bf16-mse, float-mse, float-ce, adaptive, norm | `tests/check_structural_cost.py:17-37` |

### Why conv bias was built as a separate tree (question 2)

- The original host route (`torch_xdna_device.cpp:10589-10599`) summed dY on the CPU. Its own TODO says: *"dY's channel sums from the stage that wrote it (a BatchNorm backward's output), no host read of dY."*
- The NPU tree (`conv_bias_plan.h`, `conv_bias_execution.inc:1-3` "optional side result at the original convolution backward event") then removed that host crossing on 2026-11-20 (CURRENT.md:43, "tiled bias-gradient host crossings eliminated"). It used only existing engines (`float_loss` frames plus `parameter_pack` copies) under the frozen compiler `e466…`.
- The only semantic requirement recorded is in `conv_bias_plan.h:5`: *"Copy exact published BF16 row bits before widening and reducing per channel"*. Widening is exact (`float_loss_frame.h:89`), the partials are FP32, and there is a single RNE narrowing (`fp32_fold.h:29-35`). This matches torch CPU `sum({0,2,3})` on BF16: FP32 accumulation and one rounding. The FP32 summation order differs from torch in both the tree and any replacement.
- **No evidence was found that the epilogue sums were rejected on numerical grounds.** The tree exists because:
  1. no stage published a plain Σ dY to a consumer, since the epilogue's sums are wired only to the BN coef stage;
  2. for U-Net, dY is written by a BN-backward **sum/materialize** stage, which has no sum fragment;
  3. a `_designs` change was not available at the time.
- Known related debt: "deferred conv bias double rounding" (`docs/agent-context/design/step4-extensions/074…:6`).

## 2. C1: Linear as the streaming 1×1 stage, for any shape

### 2.1 What is missing for any K, O and batch

1. **One route.** Three frontends with different caps and engines (§1) have to become one planner catalogue entry: Linear → dense 1×1 stage (fwd), dense 1×1 stage with Wᵀ (dX), dW 1×1 map stage (dW), plus a dbias sum (§3.2).
2. **K > 4096.** The width cap is `step_planner.inc:495`. Separately, the window engine reads multi-source parts of ≤8 chunks because of the BD budget (`conv3x3w.py:984-1015`). A single-source direct-rows read is already one 4-D BD `[chunks, ROWS, WIN_ROWS, k]` (`conv3x3w.py:888-891`), so K is bounded by the BD dimension size (≤1023 chunks ⇒ K ≤ 65472 per BD, repo-asserted) and by the 2²⁰-word stride. Larger K needs a documented split: chained BD parts within the 16-BD budget, with the same in-core FP32 accumulator.
3. **Accumulation numerics (blocking).** On the conv engine, K = 25088 means 392 BF16 roundings of the running sum. The error grows roughly as `2⁻⁸·√(K/64)/√3` of the partial-sum magnitude, which is about 2–3 % at K = 25088. That is already close to the `2⁻⁵` slack, and **no fixed tolerance holds for general K**. The current verified path accumulates in FP32. So for generality the dense stage **must accumulate in FP32 across all K chunks and narrow once**. This is a `_designs` change, not a user choice.
4. **Data memory for FP32 accumulation.** C is 16 KB of BF16 [64 rows × 128 ch], and memory is full. Recommended: a **dense mode with M = 32 rows per core**, so that the FP32 accumulator [32 × 128] = 16 KB reuses the existing C object. At the end of K it narrows in place to BF16 [32 × 128] (8 KB). The drain pattern writes only those rows (a stream change; the routing is unchanged).
   - The full 128-wide B weight objects are kept, so weight traffic is unchanged. Rows per group drop from 2048 to 1024.
   - Fallback if the spike shows a problem: half-width FP32 [64 × 64] using the existing mode-0/1 half path. It doubles B traffic unless B is narrow-packed.
   - Both stay inside the window data path, so this is not a new program family.
5. **Rows = samples.** Fold writes one sample per 9 padded rows (9b+4, wp 3), which wastes 9× compute and X traffic for large B. engine_catalogue.md lists the dense entry as "1 tap, rows = samples". The dense stage should read **unpadded sample rows** (tap row offset 0, `m_total = B`, valid-row mask = all rows < B). That is native geometry plus an RTP value; check whether the core assumes a halo when computing masks.
   - Folded image inputs (flatten of a conv output) keep the fold with pixel-major columns (`pixel_columns.h`) and permuted weight columns, already the pixel_linear contract.
   - The fold output row stride becomes "one row per sample", not 9b+4. That requires a fold `--out` geometry variant: DMA pattern only.
6. **O > 128 inside one stage.** Today C > 128 means one stage stream per 128-channel block (041 part-01 "C > 128 done … every stage per 128-channel block"). That makes instructions ∝ O/128. Add an **out-block iteration**: the core loop count becomes blocks × groups (RTP); X is re-read per block (task `repeat_count`, ≤255, or chained re-starts); B advances by the block's objects; C drains at a channel offset of 128·block (one extra dimension). No core code change is expected beyond the loop count.
7. **dX = 1×1 with Wᵀ, 1 tap.** Today a transposed 1×1 uses 9–10 tap slots (`flat_weight_pack.py:54-58`, `pixel_linear.h:27-32`). Add a transposed kernel-1 packing with `per = 1 (+prologue)` and dense-mode dX. The reduction runs over O, using the same FP32 dense accumulation.
8. **Weights per step.** F (forward) and D (transposed) objects must be produced on the NPU by the existing `adam+pack` / `flat_weight_pack` record path, not repacked on the host every step.
   - `flat_weight_pack.weight_objects(kernel=1, transpose)` exists (`flat_weight_pack.py:39-60`).
   - **Verify:** the coverage limits at K = 25088 and O = 4096, and that `adam_layout.h` admits kernel-1 flat members of that size. The VGG classifier Adam arena of 1.2 GB was allocated on 18 Nov (CURRENT.md, dense frontier).
   - If the host packs per step, the speed target fails. This is the largest hidden cost risk in C1.
9. **dW 1×1 map, any K and O.** The current `PixelFlat` dW limits are `cin ≤ 64` chunks and `cout ≤ 32` chunks, with **one stream per (ci, co) pass** (`dw_stream.h:165-185`). Needed:
   - **Column map (approved):** each of the 3 dx columns reads its own ci chunk (kernel parameter `dx_stride`: the window offset of column dx is a whole chunk window, not `dx*8` elements, `conv3x3w_dw_kernel.cc:58`). This gives a 3× gain.
   - **Row map:** each core row's X window base is a different ci chunk instead of `dy·wp`. This is a DMA base offset only. **Verify** that core rows map 1:1 to dy, then waste goes to 1×.
   - **Pass loop in one stream:** RTP pass count; X/dY patterns gain a pass dimension; FP32 tile drain per pass. Instructions become independent of K and O.
   - Lift `kMaxDirectInputChunks` and `kMaxChunks` for this map. Keep `kMaxDirectRowStride` (2²⁰-word stride), and above it use the existing "one group per task" precedent (042 part-02:2).
10. **Planner and executor.** Replace `image_linear` and `pixel_linear` (and the `dense_layers` 1×1 special case) with one catalogue entry (`planner_catalogue.py:75-88`) and one executor that emits ≤1 stream per direction, independent of shape. Remove the per-tile `action()` loop and the gather/stitch transport (`image_linear_execution.inc`, `image_linear_transport.py`). Keep `image_linear` only until the replacement passes, then delete it, since it is a 027 shortcut.

### 2.2 Native-only vs `_designs`

| Piece | `_designs` | native / Python frontend |
|---|---|---|
| Dense FP32 mode (M=32 acc32, narrow once, drain pattern) | `conv3x3w_kernel.cc` (second `matmul_window_scratch` instantiation with FP32 C load/store, narrow emit), `conv3x3w.py` (`--dense` mode, RTP, drain pattern), `window_program.py`/`engine_catalogue.py` (engine `dense` selectable via `--engines`) | `window_stream.h` recipe for dense, planner Kind |
| Unpadded sample rows + fold to sample rows | `conv3x3w.py` fold out-geometry variant, dense mask from `m_total` | geometry in `step_planner.inc` / `spatial_fold.inc` |
| Out-block iteration | `conv3x3w.py` (B/C patterns, loop count) | recipe field, key |
| 1-tap transposed pack | `flat_weight_pack.py:39-60`, `parameter_pack.py:143` | `adam_layout.h` member geometry |
| dW column/row map + pass loop + dY sums (§3.2) | `conv3x3w_dw_kernel.cc`, `conv3x3w_dw.py`, `dw_engine.py`, `dw_flat_output.py` | `dw_stream.h` (new `Map1x1` recipe, keys), `dw_execution.h`, `dw_operand_geometry.h` |
| One Linear entry | none | `planner_catalogue.py`, `step_planner.inc`, new `dense_linear.h` + `dense_linear_execution.inc`, `dense_layers.py`/`pixel_linear.py`/`image_linear.py` frontends, `torch_xdna_device.cpp:13642-13664` registrations |

### 2.3 PyTorch semantics risks (to be covered by host tests)

- **Flatten order.** Channel-major `view(B, C·H·W)` against pixel-major rows. Weight columns are permuted through `pixel_columns` and dW is un-permuted with `original_column()`. Padding lanes in non-multiple-of-64 C must be exact zeros on read and skipped on write.
- **Lead dimensions** `[*, K]` (3-D transformer-style inputs), non-contiguous inputs (copy as `matmul` would), `bias=None`, and tied or shared weights (dW accumulation into the same `.grad`).
- **Autograd coverage.** `needs_input_grad` combinations and double backward (`pixel_linear.py:36-49`).
- **Version counters.** Saved-tensor version checks for the original view (`pixel_linear.py:51-58`).
- **dtype.** FP32 and FP16 Linear stay on the CPU composite (`dense_layers.py:33-35`). This must be **reported as missing coverage** (018), not silently accepted.
- **Overflow.** int32 index overflow (`O·K ≤ 2³¹−1` today, `image_linear.py:9`) has to become 64-bit-safe or be split by documented limits.
- **Numerics.** The dense stage gives bfp16ebs8 products and FP32 accumulation with one narrowing, equal to the current verified dW-engine path. The bias ones chunk adds `bias·1` inside the same FP32 accumulator, so torch's `addmm` bias is included before the single rounding. Today's dense chain also rounds once with the ones chunk; check against 074 "double rounding" when the bias is deferred.

## 3. C2: bias gradients and streaming reductions

### 3.1 Is the epilogue semantically equivalent?

Yes, as arithmetic.
- `epilogue_half` sums `gv`, the exact BF16 values it stores, in `accfloat` (`conv3x3w_kernel.cc:609-610`), with pads masked to zero. That is exact widening plus FP32 accumulation.
- The cross-core combine and the single narrowing would make it equal to the tree's semantics (FP32 order differs, as it already does from torch).

But there are three structural mismatches with the approved wording ("the existing channel-sum epilogue on the backward stage that reads dY"):
1. The epilogue sums the **output** of the stage it is attached to: the producer of dY, not the stage that reads dY.
2. Its partials go only to the BN coef stage. A bias needs a new combine and narrow stage.
3. U-Net's dY is produced by a BN-backward **sum/materialize** stage, which has no epilogue.

### 3.2 Recommended route (needs user confirmation, see §8 Q1): dY channel sums inside the dW stage

- The conv's (and Linear's) own **dW stage already reads dY**, and each dW core already accumulates FP32 over **all** pixels in L1 (`conv3x3w_dw_kernel.cc:1-15`).
- Add a ~0.2 KB fragment. Before the bfp16 conversion of `dy` (`:46-53`), accumulate the exact BF16→FP32 per-co sums (32 co per core).
- Emit them once per co block, from the cores of ci pass 0 and the first ci block / dy row, in the FP32 drain. Narrow once to BF16 in the flat output.
- Result:
  - exact tree semantics, with no combine stage and no extra dY read;
  - independent of who produced dY: epilogue, BN sum stage, loss, merge or host input;
  - covers conv bias and Linear dbias with one mechanism;
  - removes `conv_bias_plan.h` and `conv_bias_execution.inc` entirely.
- **Precondition, already required by dW correctness:** dY pad rows are zero (`conv3x3w_kernel.cc:502-503`). Host test: a dY producer with non-zero pad rows must be sanitized as dW already requires (`tests/test_dw_row_sanitize.py`).
- **Fallback** (bias without an NPU dW stage, e.g. frozen weight with trainable bias): the streaming reduction of §3.3 in column mode. It is never the old tree.
- **Alternative if the user prefers the producer epilogue literally:**
  - enable `sum_g` on the producer stage;
  - add a `coef` "bias" mode that sums the 32×groups partials and narrows once;
  - add sum statistics to the sum/materialize stage for U-Net.
  - That touches three fragments in the fullest program (16320 B), with high Case A risk, and still needs the fallback.

### 3.3 Streaming in-core accumulating reduction (rows engine, reduce mode)

- **One action per reduction:**
  - The core loops over the whole tensor (RTP count).
  - It keeps one FP32 accumulator per lane, using the existing integer-IEEE helpers (`float_loss_bits.h`) wherever bit-level torch agreement is asserted today.
  - It folds lanes in a fixed order and narrows once.
- **DMA:** one shim task per operand with an ND pattern (4th dimension iterating, unchained). The memtile ring (`configure_ring` / `queue_ring`) frames data. A small header object or the RTP carries the mode, count and divisor. **The data frame no longer carries a per-frame header**, and that is what removes the per-frame gather copies.
- **Multi-core:** each core reduces a contiguous share in a fixed order, then core (0,0) folds the 32 partials in a fixed order inside the same action (memtile hop, locks). Deterministic for a given shape.

Per op, the semantics to preserve:

| Op | Today | Streaming mode must keep |
|---|---|---|
| Gradient norm | `Square` (BF16→FP32 square) per 256-value tile, then `Fold` levels, `Singleton` abs path (`gradient_norm.h:20-110`) | Squares in FP32 IEEE (integer path where asserted), RNE adds, a single final result; keep the singleton path and the subnormal-partial witness (`run_gradient_norm_numbers_hw.py`, 259-value case, notes 2026-11-17:12) |
| BF16 MSE | Each diff and diff² rounded to BF16 (`round_bf`), then FP32 sum and one narrowing (`float_loss_frame.h:55-80`, `bf16_mse_plan.h`) | The same per-element BF16 roundings, FP32 accumulation, one divide plus narrowing |
| Float MSE / mean | Sequential carry in fixed chunk order, integer IEEE add/mul/div (`float_loss_plan.h:100,126`) | FP32 IEEE accumulation. The order changes from 128-chunk sequential to lane-parallel; check that the strict fixtures still pass and note any fixture that pins the order |
| Adaptive average | Per output bin, ≤64 terms, integer-IEEE BF16 average (`adaptive_pool.h:5`) | Per bin in-core sum (not a whole-tensor reduction). The streaming part is in C3. Lift the ≤64-term cap with an FP32 running sum per bin |
| dbias fallback | — | Column mode: per-channel FP32 accumulators across rows; channels beyond one core's capacity are split across cores and passes |

### 3.4 Rows engine for losses (approved 042 design)

- Today there are two fixed-mode frame engines: `float_loss` (modes widen, narrow, mse, bf16_mse, tracked_bn, sub, abs, sign, mul, div, mean, fill, sigmoid, log_sigmoid) and `float_ce` (log_softmax ± backward, nll ± backward), one mode per dispatch (`float_loss_frame.h:21-30`, `float_ce_frame.h:1-40`).
- Target: one **rows engine** with a header containing an **op list** (≤N pointwise ops over registers a/b/t plus row reductions max/sum with a carry). The existing frame arithmetic is reused as op handlers, not rewritten, and the reduce mode of §3.3 is one of its row reductions.
- **CE rows:**
  - rows stream as `[rows, classes]` with an ND pattern;
  - rows longer than a frame (classes > 128, e.g. 1000 or 1001) are processed in **two passes over the row** (max, then Σexp), re-reading through DMA, to keep torch's `log_softmax` operation order;
  - NLL weight/ignore/reduction carries stay in the core across rows.
- **Composition stays in the planner catalogue,** from the graph's ops (017 "a new op or loss is a catalogue entry"). The planner maps log_softmax, nll, MSE, L1, BCE-with-logits and their backward passes to op lists. Ops the list cannot express remain reported missing coverage.
- **Code size:** float_loss 7536 B plus CE (separate today). The combined interpreter is an estimated 9–12 KB. It must not be co-resident with `parameter_pack` (8048 B), which C4 removes from most programs. Overflow is a Case A split, never a trim.

## 4. C3 and C4: whole-tensor loops, DMA layouts, copy mover

### 4.1 Whole-tensor task loops (float_loss / float_ce / adaptive / bn)

- **In-core:** keep `range_(binding.parameters[0])` (`float_loss.py:55-58`). Lift `tasks ≤ 16` (`float_loss.py:18`, `float_ce.py:16`, `adaptive_pool.py:18`) to a count limited only by the RTP width.
- **Core and memtile side:** use `finite_slots` rings (`split_transfers.py:16-32`, `repeat_count ≤ 255`). Beyond 2×256 frames use `configure_ring` + `queue_ring` in ≤256-pass entries, ≤4 queued, with `ring_progress` (`dma_program.py:138-180`). This pattern is already used by Adam (`weight_update.py:196-215,278-296`).
- **Shim side:** one task per operand per stage. Use one BD with an ND pattern when the frames are regular. Otherwise use chained parts of ≤ (16 − BDs in use) BDs, with `retire_sources` between parts (`dma_program.py:182-200`). Instructions then grow only with documented BD and stride limits.
- **Frame format:** separate the stage header (one object or RTP) from the payload, so payload frames come straight from the tensor's rows with no per-frame gather. This is the change that removes the `row_copy` per chunk in `float_ce_execution.inc:40-68,176-206`, `float_loss_execution.inc:143,252-263`, `adaptive_pool_execution.inc:62-77` and `bn_running_execution.inc:44-47,76-91`.
- **Float CE:** multi-row frames (`rows_per_frame = 4096 / (classes·elem)`) for small classes, two-pass long rows for large classes, and a single action. Remove `rows ≤ 4096` and `classes ≤ 128` (`float_ce_plan.h:32`).
- **Adaptive pool:**
  - Adaptive bins have at most 2 distinct window sizes per axis (floor/ceil), so ≤4 pattern classes. Each class becomes one ND pattern, not per-bin gathers.
  - Bins with overlap (upsampling, as VGG 4×4→7×7 does) are re-read by the DMA.
  - The global average (output 1×1) uses fold + dense 1×1 with W/(HW) when followed by a Linear (042). Otherwise it is the reduce mode.
- **BN tracked running stats** (`float_bn`): the same loop lift and frame split.

### 4.2 Layout transforms as DMA patterns

| Gather/stitch today | Replacement |
|---|---|
| image_linear gather/stitch | removed with C1 |
| conv-bias row copies | removed with C2 |
| CE / float_loss / adaptive / bn per-chunk `row_copy` | payload ND patterns (§4.1) |
| `row_copy::Plan` rectangle lists | merge rectangles with constant strides into ≤4-D patterns in native (`row_copy.h`); if not mergeable, BD chains (§4.3) |

Remaining gather sites to audit, keeping those with a real dependency: `chain_executor.inc:2172-2179,4175-4278` (sum-fold gathers), `norm_execution.inc:56,137` (replaced by §3.3), and Adam layout planes (`adam_layout.h`; out of C scope, but listed so the structural check reports them).

### 4.3 Copy mover with chained BDs (C4)

- **New `copy_chain`** in `parameter_pack.py`, or better a DMA-only `copy` engine. `engines-copy--none` is 304 B, so pure-copy programs drop `parameter_pack`'s 8 KB of core code.
- **One shim MM2S task** with a chain of ≤k BDs (rectangles or ND patterns), mirrored by memtile fill/read rings and a shim S2MM chain of ≤k BDs. **One completion token** goes on the final S2MM BD. k = 16 − BDs reserved by the stage (`dma_resources.py:96`).
- **≤4 tasks queued** per channel. For more than k rectangles, waves alternate two BD halves with `retire_sources` in between, and a single terminal `retire_drained`.
- **Native `row_copy` planner:** emits a copy plan per tensor (`B4` in plan.md), not per part or tile, and merges regular rectangles into patterns.
- **Hazards to encode:**
  - no stride 0 (`weight_update.py` "zero stride would wrap");
  - a chained BD cannot repeat its 4th dimension (`window_stream.py:259-291`);
  - memtile queue-ID mask and bank workarounds (`docs/development.md` "Shared stage storage");
  - word (4-byte) granularity, with BF16 odd offsets handled by aligned envelopes as in `flat_weight_pack.py:1-5`.

## 5. Program memory (16 KB code) per fragment

| Fragment | Base | Estimate added | Risk |
|---|---|---|---|
| dense (FP32 matmul instantiation + narrow emit + loop) | conv 2816 | +1.5–2.5 KB (one matmul + converter pair measured 1104+976 B, engine_catalogue.md §1) | Low alone. **High** if co-resident with prologue+stats+coef (16320). The partition must place the dense stages in a program without coef, e.g. `dense+copy(fold/unfold)+epilogue` ≈ 9–11 KB est. |
| fold to sample rows, out-block iteration | DMA / control only | ~0–0.2 KB | low |
| dW column/row map + pass loop + dY sums | dw 2128 | +0.3–0.6 KB | low |
| rows engine (op list + reduce + CE two-pass) | float_loss 7536 (+ CE) | 9–12 KB total | medium. Must not share a program with `parameter_pack` (8048). C4 removes that need. |
| copy chain | DMA only (`copy` engine 304 B) | 0 | low. **Reduces** existing programs by removing `parameter_pack` |
| whole-tensor loops | control | ~0.1–0.3 KB per engine | low |

- **Rules:**
  - Measure each kernel object first (`llvm-readelf -S .text`, Peano notes `docs/development.md:250-300`).
  - On unexpected growth, first check codegen bloat (`-Oz`, `noinline`, `__modsi3`, as in the memory note of 2026-11-18).
  - Then let the partition split programs (Case A) with the stated reason (027).
- **Data memory:** the dense mode reuses C; the dY sums need 32 floats; the rows engine keeps its frames. No new buffers are planned. Verify with `verify_resource_facts` (`program_resources.py:273-298`).

## 6. Lanes, order, and the single recompile

Four mostly independent lanes; each lane owns its files.
- **L-dense** (C1 fwd/dX/routing): `conv3x3w_kernel.cc`, `conv3x3w.py`, `flat_weight_pack.py`, the native dense executor and planner entry, and the Linear frontends.
- **L-dw** (C1 dW + C2 bias): `conv3x3w_dw_kernel.cc`, `conv3x3w_dw.py`, `dw_engine.py`, `dw_flat_output.py`, `dw_stream.h`/`dw_execution.h`/`dw_operand_geometry.h`, conv-bias routing and tree removal.
- **L-rows** (C2 reductions/losses + C3 loops): `float_loss*.{py,cc,h}`, `float_ce*`, `adaptive_pool*`, `float_bn_kernel.cc`, `gradient_norm.py`, their native plans/executors.
- **L-move** (C4 + DMA layouts): `parameter_pack.py` copy path, `row_copy.py`, `raw_flat_copy.py`, `dma_program.py` helpers, native `row_copy.h`.
- **Shared edits:**
  - `engine_catalogue.py`, `program_catalogue.py` and `planner_catalogue.py`: small additive entries, merged by the root;
  - `step_planner.inc`: L-dense owns the Linear entries, L-dw owns the bias entry;
  - `torch_xdna_device.cpp`: registrations only.

### Phase P: pre-recompile, host only (no `_designs` compile, no NPU)

| # | Lane | Work | Host validation target |
|---|---|---|---|
| P0 | root | Freeze the A structural harness as baseline. Add a **numerics oracle**: a CPU model of bfp16ebs8 + {BF16 running sum, FP32 accumulator} for the dense, dX and dW maps (reuse the existing "BFP-aware oracle" from notes 2026-11-18:60) | Oracle at K ∈ {64·392 = 25088, 784, 4097, 65536+64}, O ∈ {100, 1000, 4096, 4097}, B ∈ {1, 3, 8, 257}: FP32-acc passes `npu_tolerance.within`; BF16 running sum fails at large K. This documents why acc32 is required. |
| P1 | L-dense | Native `dense_linear` plan: geometry (sample rows, folded rows), K parts by BD limits, out-block iteration, F/D pack members; one catalogue entry; frontends unified | `check_structural_cost.py` linear-fwd/dx at shapes differing 4× (constant streams); new `tests/test_dense_linear_plan.py` (flatten permutation, pad lanes, lead dims, bias None, tied weights, int64 bounds); `test_planner_catalogue.py` |
| P2 | L-dw | `Map1x1` recipe, pass loop keys, dY-sum output layout, bias routing; delete the conv-bias tree from routing (keep code until hardware passes) | `test_dw_stream.py`, `test_dw_flat_output.py` (sum slot), structural linear-dw and conv-bias constant; a host reference of exact BF16 column sums vs `torch.sum((0,2,3))` |
| P3 | L-rows | Header/payload split; reduce mode plans; CE multi-row and two-pass; adaptive pattern classes; loop-count plans | `test_float_loss_plan.py`, `test_float_ce_plan.py`, `test_adaptive_pool.py`, `test_gradient_norm.py`, `test_fp32_fold_plan.py` rewritten for single-action plans; host bit-models (`test_float_loss_bits.py`, `test_float_ce_frame.py`) for the op list |
| P4 | L-move | Copy-chain planner (rectangle → pattern merge, waves ≤k BDs) | `test_row_copy.py` + a new pattern-merge property test; `dma_resources` capacity unit tests (queue 4, 16 BDs) |
| P5 | all `_designs` lanes | Write the design changes. Measure kernel objects (`.text`). Run MLIR generation unit checks only where they exist without compiling (e.g. catalogue/resource tests) | `tests/test_program_catalogue.py`, `test_program_coordination.py`, `test_program_outcome.py` with new engines; per-object `.text` sizes recorded in this plan |

Gate before recompile: the root reviews all lane diffs together, then freezes `_native` + `_designs`.

### R: one batched recompile (≈2–2.5 h)

All program images and streams are built, and each image writes `.resources.json`. `verify_resource_facts` must pass for every program (code ≤ 16384, stack, data placement).
- A Case A split chosen by the partition is acceptable and is recorded with its reason.
- A failed fragment blocks only that lane's hardware runs. Its fix needs a second recompile (see §8 Q2).

### H: focused hardware fixtures, serial, one NPU process at a time, on the frozen identity

| Order | Fixture | Real zoo shapes | General shapes |
|---|---|---|---|
| H1 | dense fwd/dX/dW/dbias vs `image_linear` tolerances (extend `run_pixel_linear_hw.py`, `run_image_linear_updates_hw.py`; new `run_dense_linear_hw.py`) | VGG 25088→4096→4096→100 B4/B8 (dropout, ReLU between); resnet 512→1000 after avgpool fold; unet/style heads where present | K ∈ {1, 63, 784, 4097, 70000}, O ∈ {1, 100, 1001, 4097, 5000}, B ∈ {1, 3, 257, 1025}, [4,77,768]→3072 with lead dims, bias None, tied weights, two Adam updates |
| H2 | dW map + dY sums (`run_conv3x3w_dw_hw.py`, `run_conv_bias_inputs_hw.py`, `run_column_dw_fields_hw.py`) | unet conv+bias→BN (C32/64/128, B6), style_net, autoencoder 4×4 s2 / transposed | C ∈ {3, 48, 96, 200, 1000}, H×W ∈ {7×9, 33×33, 1×1}, stride 2, 1×1 bias convs, frozen weight + trainable bias (fallback reduce) |
| H3 | reductions (`run_gradient_norm_numbers_hw.py`, `run_loss_backward_hw.py`, BF16/Float MSE fixtures) | unet BCE/MSE, style_net L1/MSE, clip-norm over each zoo model's parameters | sizes {1, 127, 259 subnormal witness, 10⁶+3, 10⁸}; FP32 and BF16 |
| H4 | rows/CE/adaptive/bn loops (`run_adaptive_pool_hw.py`, `run_bn_running_stats_hw.py`, CE fixtures) | resnet CE B32/1000 classes, VGG adaptive 4×4→7×7, BN running stats of the zoo | CE classes {2, 10, 128, 129, 1000, 1001}, rows {1, 4097}, ignore_index, class weights, every reduction mode; adaptive 5×9→3×2, 7×7→1; BN C ∈ {3, 96, 1024} |
| H5 | copy chain (`run_row_copy_hw.py`, `run_ready_copy_targets_hw.py`) | copies observed in the zoo receipts | >16 rectangles, odd offsets, >512 KB |
| H6 | serial zoo rerun (plan.md order 5): actions, submissions, instruction bytes, step wall time vs CPU, ABBA in power-saver | all five | — |

### Expected effect (estimates from bandwidth arithmetic, to be measured in H6)

- **vgg11_128.** Linear goes from about 239k actions and 225 s of NPU time to ≤4 streams per Linear direction.
  - Arithmetic: the classifier moves roughly 0.5–1 GB of DDR traffic per step (W as bfp16 ≈115 MB read for fwd and again for dX, dW written, Adam P/M/V/G). At about 50 GB/s (engine_catalogue.md §6) that is about 10–30 ms.
  - This holds only if F/D packing is on the NPU (§2.1 item 8).
- **unet.** Conv-bias 7.4 s → ≈0: the sums ride inside the existing dW stages and add no actions. Float loss 2.5 s → one action, about ms.
- **resnet18.** Float CE 0.6 s → one action. **style_net:** Float loss 0.6 s → one action.
- **conv_autoencoder.** Its Adam cost (3.1 s) is not addressed by C. Only C4's copies help it.
- **Still to move after C:** B items (planning/prepare), the per-group conv streams (D), and Adam submissions.

## 7. Key risks

1. **Weight packing per step for large Linear** (F and D objects for 103M parameters). Unless `adam+pack` writes them on the device, host packing dominates. Verify in P1, before R.
2. **Dense FP32 mode data memory** (M=32 reuse of C). If the drain-pattern trick fails in the spike, fall back to half-width, which doubles B traffic.
3. **Row map in dW** assumes core row = dy. Unverified; without it the gain is 3×, not 9×.
4. **BD, queue and stride limits** (16 BDs, queue 4, repeat ≤255, dim ≤1023, stride <2²⁰ words) are asserted in the repo, not checked against a hardware spec. The structural check must treat their splits as "documented limits".
5. **Changed FP32 summation order** in reductions (lane-parallel instead of sequential) can break fixtures that pin the old order. Strict tolerances are not weakened. If a fixture encodes an order that torch itself does not guarantee, report it to the user rather than edit it.
6. **One recompile:** any `_designs` defect found in H needs another 2–2.5 h build.
7. **The conv engine's BF16 running sum also affects long-K convs** (e.g. cin=2048 3×3 ⇒ 288 roundings). This is outside C, but the same dense FP32 mode could serve them. Report it; do not change it silently.

## 8. Open questions that need a user decision

1. **Conv bias route.** The approved text names the existing `TileEpilogue` "on the backward stage that reads dY". The evidence shows that epilogue sums the *producer's* output, needs a new combine stage, and does not exist on U-Net's BN sum stage. Recommended: **exact dY channel sums inside the conv's own dW stage** (§3.2). It is one small fragment, has the same semantics as today's tree, works for every producer, and also covers Linear dbias. Approve this, or require the producer-epilogue route (§3.2 alternative)?
2. **Recompile contingency.** If hardware fixtures in H expose a `_designs` defect, is a second batched recompile pre-approved? The alternative is stopping for approval each time.

Not questions (decided by the evidence and the binding constraints):
- FP32 accumulation in the dense stage is required for general K.
- The rows engine follows the 042 op-list design.
- FP32 Linear remains reported missing coverage.
- Program splits follow Case A.

## 9. Status and next action

- P0: baseline recorded; dense CPU oracle passed, including witnesses that fail with a BF16 running sum. P1/P5: the dense core and DMA sequence are wired into window dispatch. `tests/test_dense_window_worker_ir.py` verifies generated core + runtime-sequence IR, including batch 4, K=25088, O=4096. `tests/test_dense_window_stream.py` checks emitted DMA commands, addresses and lock order. These are host checks, not AIE linking, runtime routing or hardware timing.
- P2: Map1x1 and attached original-dY sums have design code and host coverage. The bias DMA target now follows the BO rather than the original StorageImpl, with a lifetime regression test. Bias-only/transposed coverage and hardware checks remain open. P3: direct Float mean, BN dispatch and CE arithmetic are partial; irregular adaptive bin origins cannot generally be expressed as one affine DMA pattern per size class. P4: chained mover and rectangle planner host-tested; callers and halfword-preserving device copies incomplete.
- §8 decisions are recorded in the parent plan: use dW-attached sums; a second batched compile is allowed for hardware-exposed defects.
- Tied-weight work: `state_fields::Dense` records one persisted coefficient order for the parameter and moments. The bounded fold worker can transform activations instead of issuing per-span weight copies; oversized incompatible projections remain open. The rows engine has tested BF16 add and exact widen-to-Adam-G streams. Host tests cover owner stamps and logical P/M/V reads, not live training.
- **Two-update H1 fixture PASS:** `gates/main7_h1_adam_grad.c3Hh2G/h1-verify.{json,log}`, native `e0ff495c33145eec`. At B=2, K=25088, O=192 the streaming path passed strict checks for forward, dX, paired dW/dbias, old gradient aliases, final parameters and both Adam moments, and readers of the updated weights. The verifier checks a direction-correct device pack before each contraction using the catalogue's submission key. The strict whole-reshape fixture also passed on hardware (`gates/main7_loss_split_hw.pRurPR`). These are correctness results, not speed measurements. VGG-scale warm-up/steady timing, broader shape and tied-weight coverage, structural costs and final zoo/crossing acceptance remain open.
- **R3 hardware gate incomplete** (`gates/main7_R.BVT4cp`): H1 and the five focused window fixtures passed. Strict reshape, wide pool and all five zoo models did not pass. Style net could not open the device after driver recovery failed; its model path was not tested. After reboot, `gates/R3-vgg11-first.htt92f` captured one timeout in a joined conv → combine → conv command; NPU work stopped at that timeout.
- **VGG forward timeout fixed on hardware:** the mixed image's transform stream now encodes zero tap work and two transform blocks. The image and all three streams compiled (`gates/vgg-replay-host.1HgcbP`), with unchanged instruction sizes and 15,264 B max core code. The same joined command passed on hardware (`gates/fixed-vgg11-first.xpN3wb`), with no new driver errors. Training did not complete: backward stream `g1_w10_c8_s2x128-2x128-2x128-2x128_e128_R4` failed generation on a resident replay template mismatch; the terminal error was a missing dW row source. The emitter now retains distinct feed-and-drain and drain-only templates; the regression passes and the exact stream rebuilt (`gates/vgg-backward-host.DwdMij`). The wide-pool stream prefix fix passed both strict hardware cases (resident forward/backward and exact values/indices). **Strict reshape passes on hardware** (`gates/threshold-reshape-unet-pool.mR6Ih1`): the CLI accepts raster replay, a resident all-worker fence retires each wave, and threshold backward restores its secondary-input DMA credits. The original fixture passed no-fallback and bit-exact snapshot assertions. Wide pool still passes on the same build. **U-Net fused BN→ReLU pools pass their former failure point:** both 96×96 and 48×48 run affine stripe, the oversized mixed image splits normally, and the old tap-input bind error does not recur. The later forward BO relocation failure traced to the second half of an undersized owned BN coefficient drain; the corrected packed sink and exact emitted patches pass host tests, hardware verification pending. **AE and VGG snapshot results** (`gates/snapshot-ae-vgg.jmttol`): autoencoder's mixed image became a typed conflict and split normally, then the decoder/sigmoid path reached a native null reference in `forward_exec::Exec::shape`; original dY remains unverified. VGG's previously blocked backward stream ran and downstream dW progressed, but the first warm-up timed out in its first 25,088×4,096 Adam update. The recorded command contains 15 streams. A scratch diagnostic ran the same constituent instructions as three separate commands (`gates/vgg59-pieces.pQIn1E`): ingress 1,524.358 ms, BF16 widen 1,098.968 ms, Adam windows 155.070 ms; total 2,778.396 ms. All completed with no driver error. This supports cumulative runtime beyond TDR, but the separate command boundaries do not clear the original joined command. Eight-column direct G widening and P-only live cold dense ingress then passed strict H1 and one VGG first warm-up (`gates/dense-final-h1-vgg.6DCN6T`, design `09009077fa4c5a4c`). The former #59 completed as the original 15-stream production join under the unchanged timeout, with no new device fault or CPU Adam fallback. The three dense update scopes totaled 1,649.368 ms; #59 was not isolated in this run. Loss and other host fallbacks remain; this is not steady-state speed or full acceptance.
- **Later AE/U-Net checks:** both made it to the optimizer after their forward/backward fixes (`gates/shortcut-link-ae-unet.c41zMT`). The dW bias stream now compiles under the five-port ABI, using distinct bias and completion regions of port 4. AE's next run hit its cold watchdog at 93/170 optimizer streams (`gates/dw-five-port-ae-unet.abdBgk`); no device fault. The dominant fan-out is one distinct `parameter_pack` key per 32 mapped tiles, keyed by absolute first tile. This violates the resident-template rule; replace it with shape- and hardware-bound templates. A warmed retry checks correctness only and does not close this structural issue.
- **AE and U-Net each completed one synchronized first warm-up** (`gates/context-bias-ae-unet.BXisEq`), no new device fault. The AE receipt has all three attached bias producers in one fenced dW batch before device Adam; its prior optimizer subset fallback is gone, but MSE backward still fell back. U-Net passed its former context fault point and executed the exact B1 dW stream and optimizer. These receipts do not establish numerical parity or steady throughput.
- **Loss-prefix diagnostics** (`gates/zoo-loss-prefix.uhVziJ`): VGG compact casts plus Float CE/NLL in both directions passed on the device without cast/loss fallback. AE C3 sigmoid.out, both widens and Float MSE forward passed; backward initially hit its first-wave S2MM queue limit while the seed preload was live. Reserving that slot in the first wave passed exact/odd host compilation, then AE passed the hardware loss prefix (`gates/ae-seed-loss-prefix.A49Ejc`), including exact backward and narrow streams with no cast/loss CPU fallback. The diagnostics suppress Adam to avoid the known cold optimizer compile fan-out, so these do not verify original whole-step image selection or training parity.
- **ResNet and StyleNet follow-ups:** ResNet got through the old convolution timeout point without a driver error, but an earlier forward `g1_w4_c8_s2x128-2x128-2x128-2x128_p_b_R4` replay template failed to compile; threshold backward fell back after the chain rejected its saved BN rows, and cold compile reached the watchdog (`gates/resnet-style-first.1b1jDs`). StyleNet's exact C3 1×1 writer now declares its initialized word, and its first synchronized warm-up completed (`gates/style-c3-word-first.HKzI5E`), with NPU cast/loss/Adam and no new driver fault. The cold step took 184.15 s; tensor/scalar host activity remains and parity/steady speed are not established.
- **ResNet staged backward replay:** the `layer3[1]` slice supplied the device rows that a CPU-uploaded `layer4` input lacked, and reached forward execution (`gates/resnet-layer3-tail-cut.txlvxr`). The selected backward stream could not compile: its staged emitter rejected per-block side drains before the next block. The integrated fix keeps each block's main and side drains in FIFO order, configures the resident templates only in block 0, and preserves the single-block path. Four focused tests passed; the exact stream built under design `638d7745282231b8` (`scratch-r4-staged-diag/root3/638d7745282231b8/8874f436e32a7975`). A warm continuation of the same slice synchronized and recorded the exact staged key and selected image, 22 backward dispatch pieces, and no CPU fallback at any of the four target threshold sites or mapped-CPU BN backward (`gates/resnet-layer3-staged-warm.w1j5Li`). This corroborates the hardware route, not per-stream completion or per-site saved-BN binding; full-step and numerical acceptance are still open.
- **Compact conv input staging (`compact_copy_raster`):** still a separate `halfword_copy` submission that writes padded 128-lane rows to DDR for the conv to read back; this breaks 025. One VGG warm-up issued it 9 times: once for the 3×128×128 image and 8 times for `[*,4096,1,1]` dense activations (`gates/vgg59-pieces.pQIn1E`); H1 recorded 6 calls at 22.3 ms average (`gates/main7_R.EChIF2/h1.json`). Two cases:
  - 1×1 spatial (dense activations): compact NCHW is already channel-minor, so the layout change is a word-granular placement and must become a DMA access pattern on the producer or consumer (C3), with no core pass.
  - Spatial input: the lane interleave needs a core, and the conv core's 64 KB data memory is full. Planned route: band-serial alternation of a pack stage and the conv stage inside one submission. The pack stage writes padded rows into a memory-tile band ring, the conv stage reads its windows from that ring, and the two stages reuse one core arena (`stage_storage`: stages separated by a drain barrier). Waves come from memory-tile capacity, with one template plus replay. The per-dispatch cost must be measured against today's separate pass before it replaces that pass. Scratch IR proofs passed: the band geometry, and core-to-memory-tile band writes for even tiled and odd dual-lane cases (`~/.cache/torch-xdna2/scratch/compact-ingress-handoff/check_worker_resident_band.py`). These used fixed-BD address-only replay and a local lock chain. Not run on hardware.
  - dW still reads the saved padded rows. Removing them needs a matching prologue on the dW side.
- **Test-strictness decision (user, 2026-11-25): restore strict tests.** The audit found no default weakening. The `quick_check.py` 20% loss tolerance is unchanged since that test was created. `test_saved_gradient.py` follows the zero-based assembly ABI change. The `run_channel_initialization_hw.py` layout counts (2→4) follow the independent zero/copy producers. Its `--linear-head` option is optional and runs on the device.
- **Dense results published as rows (native `c15d0fd2acddbddd`, host change in `dense_linear_execution.inc`).** When every reader of an ordinary `[B,C]` forward or dX result accepts raster input, the executor writes the readers' 1×1-grid rows with the existing inverse raster sample stream. It no longer writes compact output for `compact_copy_raster` to re-pack. Planar-only readers still get compact output. The rows decision is part of the cached row recipe. New fixture `tests/run_dense_row_egress_hw.py`: the same native build with the rule disabled used 4 `npu_compact_copy_raster` submissions per Linear→ReLU·mask→Linear step; the fix uses 2 (only the compact mask remains), in `gates/dense-row-egress-baseline.iN2YFs` and `dense-row-egress.SzgGSV`. Case B8/K256/H129/O130 passed strict numerics. Case B3/K129/H1000/O65 fails strict dX (4.54% vs 4.23% bound), and the error is bit-identical with the rule disabled, so this failure predates the fix and remains open. Compact masks and the image input still use the separate copy.
- **First steady StyleNet timing** (`gates/style-steady5.VyemZG`, native `c15d0fd2acddbddd`, design `638d7745282231b8`, 5 steps, no driver fault). Steps 3–5 each took 1.88–1.89 s wall and 1.24 s host CPU. The CPU baseline is 0.46 s, so the NPU step is about 4× slower. Main costs in the last step:
  - **Instruction streams rebuilt and re-uploaded every step** (about 17 MB). Every replay miss is `binding_mismatch`, because step buffers move between steps.
  - **Host preparation:** `fwd_prepare` 594 ms and `bwd_prepare` 552 ms (both inclusive), `bwd_buffers_weights` 242 ms, `fwd_weights` 192 ms, `fwd_inputs` 131 ms, `float_loss.prepare` 136 ms.
  - **One input `compact_copy_raster`:** 112 ms.
  - **66 host `add_` scalar ops plus `zero_` fallbacks.**
  
  These are the steady-speed blockers. A three-step run is not steady: its third step was the first plan-cache hit, and every replay record was still empty.
- **Mapped K4 replay check** (scratch `~/scratch/main7-k4-replay/report_matrix3.log`, run after the zero-stride wrap fix; every case byte-exact with provenance checked). Replay templates are few in every case: at most 5 for fwd/rev and at most 8 for cols. With the current P layout (row stride = `cin`), odd `cin` cannot fit 16 shared shim descriptors per wave:
  - fwd/rev: 257–771 descriptor pairs per wave, of which 254–768 are gathers.
  - cols: 125–243 descriptor pairs per wave.
  
  This is the irreducible counterexample. Padding the P row stride (to 64·⌈cin/64⌉ for fwd/rev, 1024 for cols) gives at most 5 templates and 4–7 pairs per wave, except `cin=100`, which needs 20 pairs for fwd and 19 for cols. That is still more than 16, so it would also need a wave split. Padding is a **new P layout** and needs a decision before production work; it is not authorized by this scratch result.
- **StyleNet correctness fix: BN weight/bias gradients** (native `4adddcc083b6999a`).
  - **Symptom:** the 12-step StyleNet run ended with `loss nan`. Grads read before `opt.step()` showed BN affine gradients uncorrelated with CPU (cosine ≈ 0, magnitude 1e4× too large), from step 1.
  - **Cause:** `bind_bn` returned early for single-block BatchNorm (≤128 channels), so the device narrow streams (sum-B tail → FP32 frame → BF16 gradient) were never bound. `patch_address` left the unbound physical ports on the scratch base, so the streams ran on scratch and the gradient tensors stayed uninitialized. Replayed blocks (ResNet 256/512) were bound.
  - **Fix:** single-block and replayed branches now share the narrow binding. `patch_address` now fails on any unbound port instead of silently using scratch.
  - **Fixture:** `tests/run_bn_affine_grads_hw.py`, two cases, `npu_tolerance.within`: PASS.
  - **20-step StyleNet trace** (`scratch/style-nan/style_trace.py`): losses track CPU bf16, e.g. step 12 is 0.3841 vs 0.3827, and there is no NaN.
- **Steady host cost fix: writable state-field check** (`state_field_view::View::check_one_to_one`). It replaces the root-sized `inverse()` map used only for validation in `writable_state_field_input`, `optimizer_writable`, publication, and capture. That map took 56% of the steady samples (`eu-stack`).
  - **Verdict is unchanged:** an O(rank) sorted-stride proof, with the exact walk as fallback. `tests/test_state_field_one_to_one.py` covers 20k random views plus edge cases and detects a `<=`→`<` mutation.
  - **StyleNet steady result:** 1.88 s → 0.75 s per step (host CPU 1.24 s → 0.16 s). The 20-step trace gives 0.83 s including `.item()`. The CPU fp32 step is 0.46 s, so speed is not yet accepted.
- **Open defect:** `p.grad.float()` on device for the stride-2 conv weight gradient (`ConvBlock(64,128,2)`) fails with `BF16 cast lost its exact ready compact allocation`. `.cpu().float()` works. Reproduce with `scratch/style-nan/cast_grads.py`.
- **Replay-arena retention cap** (128 MiB) leaves ~0.4–0.9 GiB of step buffers per step unretained, so instruction replay misses on `binding_mismatch`. Instruction rebuild and upload cost only ~7 ms per step, so the cap is not a speed blocker. A tried 1 GiB shared budget was reverted: no gain, +0.5 GB RSS.
- **Pre-existing stale host tests** (not touched): `test_adaptive_pool`, `test_canonical_raster`, `test_coefficient_relations`, `test_forward_geometry_streams`, `test_forward_program_schedule`, `test_parameter_layout`, `test_published_rows`, `test_raw_dw_binding`, `test_saved_ready_rows`, `test_state_order_inputs`. Each fails on source-snippet or stub drift.
- **Program splits are forced by core code size** (compiler conflict records under `programs/638d7745282231b8/*/program.conflict.json`: 78 code conflicts and 6 core-data conflicts across 1,183 programs).
  - Every engine of a program is linked on all 32 cores, against a 16,384 B limit.
  - Measured per core: `copy` 272 B (adds nothing to a window program), `parameter_pack` 7,168 B, `float_loss` frame 6,672 B.
  - `window[conv,sum,coef|prologue,epilogue]` alone needs 17,632 B, so backward BN keeps one switch per layer.
- **DMA-only BN row copies moved to the `copy` engine** (native `4b4b95ec1d5ac3d4`). These are the forward/backward narrow reads and writes and the saved-to-backward exact copies. They stay one triple per BN; the unrolled tail should become one replayed template at the next design-source rebuild.
  - Fixture: `run_bn_affine_grads_hw.py` passes.
  - StyleNet (`gates/copyfam-style.*`): 92 dispatches per step (107 before, 141 originally). Steady step is 0.69–0.74 s with `.item()` per step. Losses are unchanged.
- **Zoo check on native `114594072634874b`** (strict unbound-port check plus BN narrow tail), exit 0 with no driver fault:
  - conv_autoencoder 4 steps: steady 1.39 s per step, loss 0.0834.
  - vgg11_128 4 steps: steady 8.8 s per step, loss 8.39, peak RSS 7.06 GB.
  - Neither has a parity check yet.
