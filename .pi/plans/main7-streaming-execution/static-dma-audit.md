# Static DMA audit — emit-time loops vs the template + replay rule (2026-11-27)

> **Do not trust the "Fixed" verdicts below as current.** The 2026-12-01 measurements in `plan.md` ("TOP PRIORITY" section) showed that instruction streams still grow with data size. Confirmed regressions include V10 bias table (3,798 → 4,197 words at 4× channels), and emitters added since this audit also grow (grouped spatial, AE sigmoid backward). The re-audit is `~/programy/torch-xdna2-evidence/gates/step-profile-20261201/diagnosis-and-static-reaudit.md`. Keep this file as the record of the 27 November audit.

Gate: plan.md "Acceptance changed 2026-11-22". Method: read-only code audit, no NPU run.
Rule: every DMA-emitting loop and every native per-block/per-chunk fan-out has trip
count constant or `ceil(size / named bound)`, same-geometry waves as one template +
replay (address patch + queue push). One-line bound comments required; measurement only confirms.

Measured reference (`~/.cache/torch-xdna2/gates/steady-timing.NEh5BW/*-summary.json`,
per-dispatch `words` = instruction words of the dispatch carrying the key):

| Key | Model | Words/dispatch | ms/dispatch |
|---|---|---:|---:|
| copy:rowcopy_fef7…/83fb…/35f3…/acd3… | U-Net | 1,486,948 ×4 | ~23–42 |
| copy:rowcopy_517c… + c494… + float_elementwise:n576 | U-Net | 485,030 (shared) | ~22–93 |
| copy:rowcopy_0f63… | StyleNet | 506,092 | ~13.5 |
| halfword_copy:n_8_4096_1_1_* (×6 per dispatch) | VGG | 431,268 (shared) | ~10 |
| dw:map1x1_r8_c25088_d4096 | VGG | — (agg ~855 ms / 7) | ~122 |
| sample_stream_1_8_4096… | VGG | — (agg ~414 ms) | mixed |
| parameter_pack:field_gradient_v294912… (init/gather/finish) | VGG | — (agg ~419 ms ×3) | large |
| parameter_pack:field_gradient_v147456… (init/gather/finish) | StyleNet | — (agg ~106 ms ×3) | large |

## Status (2026-11-29)

HW-zoo = strict five-zoo parity on batch B (design `c43cdb85e81057a3` / native `dfe66fbb3d2859bb`); HW-focused = isolated hardware fixture only.

| Item | Status | Evidence / remaining |
|---|---|---|
| V1/V2 | Fixed, HW-zoo | U-Net cast frame legs 1.49M → 2,036 / 1,068 words, size-independent |
| V3 | Fixed, HW-zoo | VGG planes 21,340 / 25,788 words; B8 stem 8 → 1 streams |
| V4 | Fixed, HW-zoo | fold/inverse exact |
| V5 | Not a violation | scalar plan bounded; MSE tree unreachable and conv-bias legacy executor has no callers → delete (open) |
| V6 | Fixed, HW-zoo | `float_ce_sweeps` on 32 workers, native fwd/bwd pass |
| V7 | Partial | indexed backward exact; **forward capture/merge/scatter open** |
| V8 | Fixed | tail < 64 lanes, explicit single combine |
| V9 | Already compliant | banked replay |
| V10 | Fixed, HW-zoo | equal-order role swap + native-to-flat |
| V11 | Fixed, HW-zoo (focused norm handoff also HW-focused) | short-batch dW reads live rows only (FC1 4.93 GB → 77 MB); 32-worker projection, 4 MiB scratch kept |
| V12 | Fixed, HW-zoo | 12,232 → 5,309 and 24,531 → 10,986 words |
| V13 | Fixed for affine sources, HW-zoo; V13b nearest 2× HW-focused | **other segmented transforms and multi-strip sources still use the logged host loop** |
| Worker list | Partial | fixed: Float map/loss, pool grouped, CE, bias raster/table, dense_weight_pack 32, dW projection. **Confirmed open:** row-0 `float_loss.emit_bf16_rows`, indexed NLL forward, adaptive non-sweep and uncommon max-pool geometries. **Unverified occupancy:** small-C `float_bn` and ragged production dense ingress. `state_gradient_input` and `copy_engine.emit_copy_blocks` are documented DMA-only, currently one column (bandwidth question). `emit_float_div_out` is a documented tiny scalar; legacy widen and legacy dense ingress are not production worker gaps. |

## Violations (ranked by measured cost)

### V1. dW row-copy rectangle fan-out → U-Net 1.48M-word singles
- `xdna_train/_native/row_copy.h:179` (`dw_sanitize`: `for b<batch for c<channels step 64 for y<h`),
  `:194-195` (`dw_gather`: adds `for b / strip / c / y`).
- Growth: rectangles = O(batch · channels/64 · h · strips). `merge_patterns`
  (`:27-55`) folds at most 4 extra axes, so surviving patterns still grow with
  tensor size.
- DMA effect: `xdna_train/_designs/row_copy.py:186-214` (`emit_row_copy`) runs one
  `resident.launch` per pattern per wave — words grow with pattern count, not fixed
  + waves × refill. Matches the four U-Net `copy:rowcopy_*` 1,486,948-word singles
  (transposed-conv dW row path, `torch_xdna_device.cpp:12693`).
- Fix: banked template + `block_replay`, reusing `bank_replay_port`
  (`chain_executor.inc:107-122`) as the window streams do; or route through
  `MultiRowCopy` wave replay (`row_copy.py:105-130`, waves bounded by
  capacity/`MAX_ITER`).

### V2. `copy_engine` per-element / per-part BD fan-out → same U-Net/StyleNet singles
- `xdna_train/_designs/copy_engine.py:87` (`for i in range(count)` recursion fallback:
  one tap per outer element when the ND stride is unencodable), `:47-55` (per-chunk
  single BDs when the iteration pattern is `None`), `:161`
  (`for first in range(0, len(sources), slots)` — fresh `dma.configure` per part).
- Growth: BDs/configures grow with element/row/source count instead of one template
  + replay.
- Fix: the geometry-grouped `ResidentDmaWave` replay in
  `halfword_copy.py:404-444` (phases keyed by geometry, waves at `ITER`/1023-wrap).

### V3. `compact_copy_raster` per-plane per-chunk streams → VGG `halfword_copy:n_8_4096`
- `xdna_train/_native/chain_executor.inc:5820` (`for plane < planes`,
  planes = `Grid::blocks(channels)`), `:5829` (`for first < d[0] step window`),
  `:5838` (`while written < plane_bytes` zero-fill streams).
- Growth: streams = planes × ceil(batch/window) + planes zero-fills. Each entry is
  a separate `halfword_copy` stream/key with its own DMA setup — matches the six
  `n_8_4096_1_1_*` keys sharing each 431,268-word VGG dispatch.
- Fix: one `HalfwordCopy`/raster template replayed over planes (reuse
  `halfword_raster_rows.py:20` `emit_replay_rows` + the `--raster-replay` path at
  `chain_executor.inc:6164`); host patches plane addresses.

### V4. Pixel fold/broadcast per-128-channel-block streams (no replay)
- `xdna_train/_native/spatial_fold.inc:70` (`lower_fold`: `for b < blocks: add_stream(...)`),
  `:158` (`lower_broadcast`: same per-block `add_stream`).
- Growth: streams = `Grid::blocks(channels)` = ceil(pad(C)/128), each a full separate
  stream. No `block_replay`, no bound comment. Probable producer of StyleNet
  `copy:rowcopy_0f63…` (506k words) / U-Net `517c…` shares — exact producer needs
  `--zoo-absolute` args to confirm.
- Fix: `block_replay` as in `streams_tconv` (`chain_executor.inc:3755-3775`) /
  `emit_split` (`:3734-3744`).

### V5. Scalar-fold 3-streams-per-stage; stages grow with tasks
- `xdna_train/_native/scalar_fold_execution.inc:118-120` (per stage: copy + loss + copy
  streams); stage sources `bf16_mse_plan.h:37-44`
  (`for first < tasks step window`, tasks = B·H·W·per_row, up to 4096) and
  `conv_bias_plan.h:69-…` (stages over parts × channels/64 × pixels/16 + reduction levels).
- Growth: streams = 3 × stages = O(tasks). Matches the U-Net
  `c494…/517c…/float_elementwise:n576` 485k-word group and the
  `parameter_pack:row_gradient` / `field_gradient` triples.
- Fix: one template replayed over stages (batched phases like `StateRowsInput::lower`,
  `chain_executor.inc:1352-1400`: 3 streams per op, batches replay inside the template).

### V6. `float_ce_sweeps` per-slab streams, single worker
- `xdna_train/_designs/float_ce_sweeps.py:191-192`
  (`for sweep in phases: for r in range(0, rows, slab)`) with fresh
  `select_engine` + `dma.configure` + `dma.start` per slab (`:205-237`); worker pinned
  at `:215` (`columns=(0,)`).
- Growth: streams = 3 × ceil(rows/slab). Instruction words grow with rows.
- Fix: ring + wave replay as in `float_ce.py:239-248` (cap-bounded `resident.launch`
  loop); shard over columns.

### V7. `float_ce_nll` index sort/capture per-chunk streams
- `xdna_train/_designs/float_ce_nll.py:543-560` (`sort`: bitonic levels ×
  `for row in range(0, rows, 2*size)` → one `emit_index_merge` stream per pair),
  `:543`/`:559-561` capture/scatter per `INDEX_CAPTURE_ROWS` chunk.
- Growth: streams = O(rows log rows) for sort + O(rows) for capture/scatter.
  (Structural; CE/NLL keys are small in the steady logs but this violates the rule absolutely.)
- Fix: template + replay over index ranges, reusing the ring pattern in `emit_nll`
  (`:638-652`, waves at the 256 bound).

### V8. Column-bias raster tail: per-chunk configure + start
- `xdna_train/_designs/column_bias_raster.py:119-132`
  (`for first in range(direct, channels, CORE_OUTPUT_BYTES//2)`: 7-task
  `dma.configure` + `dma.start` per iteration).
- Growth: configures/starts grow with channels. (AE raster bias 2–7 ms; fix while touching.)
- Fix: the ring + `for first in range(0, full, cap)` replay in the same file (`:101-107`).

### V9. `loss_reduce` per-channel BD fallback (conditional)
- `xdna_train/_designs/loss_reduce_stream.py:438-444`
  (`taps.extend(DmaFrame(...) for c in range(self.channels))`,
  `... for i in range(members)`) when `plane >= SHIM_STRIDE_HALFWORDS`.
- Growth: BDs grow with channels whenever the 20-bit stride field is exceeded.
- Fix: split planes to keep the ND stride encodable, or banked replay; never one BD
  per channel.

### V10. `parameter_pack` bias-table per-block launches + span fan-out
- `xdna_train/_designs/parameter_pack.py:496` (`for b in range(spec.blocks)`:
  `resident.launch` per block), `:516` (spans over
  `bias_targets × bias_bytes/size`), `:389-401` (`copies`: one `ObjectCopy` per
  tile × record × destination).
- Growth: launches/spans/BDs grow with blocks/bias size. The first loop of the same
  function already does the right thing (`:460-467`, waves at
  `cap=(4*256//bias_objects)//per_chunk`); the second half was never converted.
  Matches the VGG/StyleNet `field_gradient_*_init/gather/finish` word mountains.
- Fix: extend the `:460-467` wave pattern to the fan-out half; keep
  `affine_copy_spans` coalescing and replay one banked template.

### V11. `dense_sample_stream` wave-count-proportional rounds
- `xdna_train/_designs/dense_sample_stream.py:271-296` (`raster`: yields per
  `c/y/x/r` tile — O(channels·H·W)), `:481` (`for k in range(max(len(owned)))`:
  one launch per round with distinct per-wave BDs).
- Growth: rounds = max per-column waves; `templates` grouping (`:440-450`) is
  defeated by interleaving template runs round-robin. VGG `sample_stream_1_8_4096`
  cost sits here (~127 ms of the dense total).
- Fix: replay per template run (all waves of one template geometry before moving on),
  as `state_rows.py:600-660` does per batch.

### V12. `raw_flat_copy` per-4-channel drains → per-block BDs
- `xdna_train/_designs/raw_flat_copy.py:48-51` (one drain per 4-channel group →
  `CopyBlock` per drain), via `emit_copy_blocks` per-epoch configures
  (`copy_engine.py:149-171`).
- Growth: blocks/BDs grow with channels.
- Fix: one template + replay over co-blocks (same fix as V2).

### V13. Host per-element stem pack
- `xdna_train/_native/chain_executor.inc:975` (`stem_shift_input`:
  `at::parallel_for` over rows × taps × channels with per-element copies + device sync).
- Growth: host work O(B·H·W·C); host packs tensor data (incident-1 class), gated only
  by `n > 64 → nullopt`. No template+replay possible on this path by construction.
- Fix: device-side gather, or a `tiny`-by-construction comment if it stays.

## Historical worker findings (use the Status table for current disposition)

1 core, no comment: `float_loss.py:602` (`emit_bf16_rows`), `:836`
(`_emit_bf16_column_rows` general path); `float_bn.py:84`; `float_ce.py:186`;
`float_ce_sweeps.py:215`; `float_ce_nll.py:401,469,506`;
`dw_logical_project.py:121-127` (single shim/core/memtile column 0 — this is also the
largest VGG cost, `dw:map1x1` ~122 ms/dispatch); `state_gradient_input.py:133-136`
(single `memory[1]`/`shims[1]`); `copy_engine.py:emit_copy_blocks` (column 1 only —
DMA-only, no kernel; needs the tiny/DMA-only comment); `max_pool_stripe_dma.py:52-56`
(default `workers` = single sheet worker when `None`); `parameter_pack.py:422-440`
(bias table: column 0 core + column 1 DMA).
8 of 32 (row 0 only): `float_loss.py:552` (legacy widen), `:1044` (`emit_float_div_out`);
`dense_state_ingress.py:358,433`; adaptive non-sweep routes
(`adaptive_pool_sweep.py:~400,~437`, `col==row==0`).
16 of 32: `dense_weight_pack.py:232` (`rows = 2`).
Documented singles (pass, keep): `loss_reduce_stream.py:1140` ("Exactly one bounded
combine frame"), `:1458` norm/statsmean ("exact ordered fold … on one worker").
`emit_float_loss` (`float_loss.py:1133`) already spans columns × `INPUT_PARTS` rows —
verify `INPUT_PARTS` = 4 at dispatch (→ 32 workers), do not "fix".
A2-fixed 32-worker paths (pass, do not regress): max-pool grouped route, adaptive
counted-planes route, compact NCHW raster, row-copy routes, `emit_nll`
(`float_ce_nll.py:579`, default all-workers), `dw_logical_project` DMA is banked by
geometry (worker count is the remaining gap, not the DMA).

## Correct patterns to reuse (do not reinvent)
- Geometry-grouped phases + `ResidentDmaWave` replay, waves at named bounds:
  `halfword_copy.py:404-444` (ITER/1023-wrap), `:451-489`, `:502-546`;
  `float_loss.py:700-760` (256/1024), `float_ce.py:239-248` (64 + 4×256),
  `float_ce_nll.py:638-652` (256), `loss_reduce_stream.py:1004/1246`
  (`cap=(QUEUE_ENTRIES-1)*QUEUE_REPEAT`).
- Native banked template + `block_replay`: `chain_executor.inc:107-122`
  (`bank_replay_port`), `streams_tconv`, `emit_split`, `bind_up`, `lower_bn`.
- 3-streams-per-op batched phases: `StateRowsInput::lower` (`:1352-1400`),
  `state_rows.py:600-660`.
- `dw_logical_project.py:133-200` per-geometry bank cache + `COMPACT_REPEATS` waves
  (DMA side only).

## Suggested fix order (by measured ms)
1. V1 (+V2) U-Net 1.48M-word singles. 2. V10 field-gradient triples (VGG/StyleNet
   largest aggregates). 3. V11 dense sample (VGG 127 ms) + dw worker spread (VGG
   `dw:map1x1` 122 ms/dispatch, DMA already banked). 4. V3 VGG halfword fan-out.
   5. V4 fold/broadcast replay. 6. V5 stage folding. 7. V6–V9, V12–V13.
