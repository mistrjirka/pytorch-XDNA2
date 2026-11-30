# A2: max-pool, adaptive sweep and copies on all 32 cores (plan, 2026-11-26)

Status: **plan only.** Nothing is written or built. All evidence comes from reading the code, the gate logs, and a disassembly of the cached kernel object. That object is `programs/3e213f41ee0ff6eb/.../max_pool_stripe_kernel-1a03ee495f53d19c.o` (the same hash in designs c2693…, c25a…, 3e21…), disassembled with pinned `llvm-objdump -dr`. The listing is in `/tmp/a2plan/mpr.dis`.
Order: this work starts after the A1 gate finishes (see §5). Plan order (2) of the "Full-array audit".

## 0. Shared topology facts (from `broadcast_split_dataflow.py`)

Per column:
- **Shim:** MM2S 0 goes to memtile S2MM 4 and MM2S 1 to memtile S2MM 5. Memtile MM2S 1 goes to shim S2MM 0, the only egress.
- **Memtile:**
  - S2MM 0..3: row r's core MM2S 0 goes to memtile S2MM r.
  - MM2S 0: one channel, packet-switched (broadcast ID 2, row IDs `PACKET_ROWS=(4,1,8,16)`), to core S2MM 0.
  - MM2S 2 (column 0 only): object broadcast to every core's S2MM 1.
- **Memtile locks (12):** 0/1 input (counts row parts, `INPUT_PARTS=4`), 2..9 = four per-row output pairs, 10/11 second input.
- **Core locks (7):** in, second, out (free/full each), dispatch.
- **Arenas:** 512 KiB memtile and 64 KiB core per stage. Stages separated by a drain reuse the same arena.

All channels, routes and lock IDs that 4 rows need already exist and are already used by `dense_weight_pack._emit_phase`. **A2 needs no new routes, no new lock IDs and no topology change.**

**4-row contract (applies to every engine below).** Memtile MM2S 0 serves rows 0..3 in a fixed BD order, and MM2S 1 drains them in that same order. This has three consequences:
1. Rows of one column must advance in lockstep on work of the same geometry. A row that falls behind stalls its siblings: head-of-line blocking on MM2S 0/1.
2. Unequal tails go into a separate phase with fewer rows (rows = 4, then 2, then 1), as `dense_weight_pack.phases()` does. Rows never get different frame counts inside one template.
3. Core input must be effectively ≥ 2 deep (two slots, or "push into a private ring and release at once", which max-pool already does). Otherwise MM2S 0 sits waiting on a busy row.

## 1. Per engine: current state and change to 32 workers

### 1.1 Max-pool (`max_pool_stripe.py`, `max_pool_stripe_dma.py`, `max_pool_stripe_kernel.cc`)

**Current state**
- **Workers:** 8. `column_workers(slabs,batch)` gives one row-0 core per column; rows 1..3 only drain the affine coefficient banks.
- **Frame sizes:** `ROW=2048 B` core ingress (one input row of `iw×lanes` BF16); `INDEX=8192 B`; output `ROW+INDEX=10 KiB` (a packed V row plus an i64 I row); `CARRY=32 KiB` row ring.
- **Lanes:** chosen by `stripe_lane_count`. For VGG pool 1 (B8 C64 128²→64²) lanes=8, which makes every DDR run 16 B for both input and values, and 64 B for indices.
- **Memtile:** `in` 2 KiB with one slot. `out` is `SHEET_BYTES≈502 KiB`: a whole sheet is staged so the V sheet and the I sheet drain separately.
- **Handshakes:**
  - per input row, 1 core lock pair plus 1 memtile in-lock pair, with a single slot at both levels, so shim prefetch is serialized behind the core;
  - per output row, 1 core out pair;
  - per sheet, 1 memtile out pair.
- **Waves:**
  - Staged forward: `worker_schedule(workers, max_group≤64)`. VGG pool 1 has 8 slabs × 8 batch, so each column gets 1 slab × 8 items. That is **one wave**, so fences are not its cost.
  - Non-staged forward and backward: one wave per `stripe_waves` slice per sheet (`worker_schedule(...,1)`), each with `retire_drained`.
- **Words:** 9 068–9 692 per dispatch, flat across shapes (`combo.XATyMj/vgg11_128.log`).
- **Measured (`combo.XATyMj`, B8):**
  - pool 1 forward: 20.7–30.7 ms for 8.39 M input elements, or ~19.7–29 ns per input element per core;
  - pool 1 backward: 29.6–45.9 ms;
  - later pools: 2.5–20 ms.

**Change: rows split the channel slab** (proposed; the implementer can choose otherwise if a check fails).
- **Partition.**
  - A column takes a *column slab* of `4·lanes` consecutive channels. Row r takes the sub-slab `[r·lanes,(r+1)·lanes)`, for the same batch item and the same y.
  - Columns are still partitioned by `column_workers` over (column slab × batch).
  - Every row of a column sees an identical row sequence, which satisfies the lockstep contract by construction.
- **Ingress.**
  - Shim MM2S 0 reads one rectangle of `width × 4·lanes×2 B` per row. For VGG pool 1 the DDR run grows from 16 B to 64 B; the bandwidth table puts 64 B runs at ~3.7× the 16 B read rate at 8×1.
  - The memtile `in` frame holds one group: 4 × ROW = 8 KiB, double-buffered = 16 KiB, with `INPUT_PARTS` lock units as already declared.
  - Memtile MM2S 0 sends per row r one BD: `dims=((width, 4·lanes·2),(lanes·2,1))`, offset `r·lanes·2`, `packet=(0,PACKET_ROWS[r])`.
  - Core rx is unchanged: one ROW frame, which the core pushes into its ring and releases at once.
- **Backward.** dY on S2MM 4 and indices on S2MM 5 get the same split. `indices` is 4 × 8 KiB × 2 = 64 KiB. MM2S 0 sends `in_r` then `idx_r` per row, and core rx keeps its two frames.
- **Egress.**
  - Each row writes its existing packed `[V|I]` frame to memtile S2MM r (locks 2+2r / 3+2r, depth 2 × 10 KiB × 4 = 80 KiB).
  - Memtile MM2S 1 drains one *combined* output row per y: 4 BDs for the V parts (lanes·2 B per pixel each) form one V row of `4·lanes` channels, then 4 BDs for the I parts.
  - Shim S2MM 0 uses the existing two-BD `forward_egress` style, [V row, I row] per visit with repeat ≤ 64, so V runs become 64 B and I runs 256 B.
  - This **replaces whole-sheet staging**. A whole 4-row sheet is 4×327 KiB for pool 1 and does not fit 512 KiB, so the per-sheet V/I deinterleave moves to per output row.
  - Memtile BD count: MM2S 1 needs 8 BDs per slot × 2 slots. The 48 memtile BD IDs are split by channel parity (`dma_resources.py`), so check the budget through `dma_resources` in the host test.
  - Fallback if the check fails: make the drain one BD with a 3-D pattern over the 4 row slots, which requires the slots to be contiguous.
- **Memtile budget per column:** in 16 KiB + indices 64 KiB (backward only) + out 80 KiB = 160 KiB, against 512 KiB today. Locks: 0/1, 2..9, 10/11, all already declared. Channels: S2MM 0..5 and MM2S 0, 1 (and 2 in column 0 for coefficients), all already routed.
- **Core budget per core:** unchanged, about 54 KiB (carry 32 + in 2 + idx 8 + out 10 + stack 2). No core double-buffering is added. The ring push already frees the slot.
- **Lane rule.**
  - Choose `lanes` as now, but also require `4·lanes | common` (gcd of the physical planes and coefficient widths). Search downward from the capacity maximum.
  - If no aligned `4·lanes` exists, or `C < 4·alignment` (tiny C), use phases: rows=2, then rows=1, on the remaining slabs. The emitter must carry a comment stating that this is tiny by construction.
  - Affine mode needs `4·lanes | coefficient_width` (64 or 128), so lanes ≤ 16 or 32. Row r's `first` is `column_first + r·lanes`. The core already receives the coefficient bank by broadcast on S2MM 1.
- **Ordering and tie contracts.** These are unchanged, because each lane still has exactly one owner core and the kernel arithmetic is untouched:
  - first-max ties (`replace` only on a strictly greater value);
  - last-NaN-wins;
  - ±0 equal;
  - an empty window keeps its nominal index;
  - i64 indices: the low word is the index and the high word 0. The i32 vector path only applies when `ih·iw < 2³¹`; otherwise the scalar i64 path runs;
  - backward contributions stay in (oy,ox) order per lane, with the scalar exact add on repeats;
  - carry is per core and per sheet.
  The partition change is only a layout permutation of which lanes a core owns.
- **RTP:** per core through `start_dispatch(worker_args(col,row))`. Add a `row` slab offset, so the parameter count grows from 19 to 20. `ImageEngine` reserves `32+4*(PARAMETERS+1)`.

**Kernel fix, conditional on M-K below.** The disassembly shows that `-Oz` outlines the `aie::` helpers. See §2.

### 1.2 Adaptive sweep (`adaptive_pool_sweep.py`)

**Current state**
- **Workers:**
  - counted-planes route (VGG, ResNet): 8 row-0 workers through `column_workers(planes,n)`;
  - planar, one-plane and strip-walker routes: one worker, (0,0).
- **Frame size:** **one pixel** = `lanes×2 B` (128/256 B BF16, ×2 for FP32 in mode&2). Single-slot rings at core and memtile both ways (`routes()`).
- **Handshakes:** one lock pair per pixel at core in, core out, memtile in and memtile out. A tiny frame with a full handshake is the likely per-element limiter, but this is unmeasured.
- **Waves:** `ceil(max batch / sample_wave)`, with `sample_wave=min(64,1024/(planes·pixels))`. All columns are fenced per wave.
- **Measured:** VGG adaptive 536 → 72 ms per step on 8 columns.

**Change**
- **Counted-planes route.**
  - A column takes 4 consecutive planes (or 4 batch items when `np_<4`). Row r takes plane `p0+r`.
  - The memtile `in` frame becomes a group of 4 pixels, one per row (`4·pixel` B, 2 slots). Memtile MM2S 0 sends part r with `PACKET_ROWS[r]`.
  - The shim read is unchanged, except that the plane axis becomes the innermost counted axis below the pixel. That requires a DDR read of 4 plane-pixels per group: `dims=((count,ss),(sh·sw, pixel),(4,so),(pixel,1))`. Check the 1023 and 20-bit limits against `so<4·2²⁰`.
  - Output mirrors this: S2MM r per row, and MM2S 1 drains 4 pixels per group. The shim write uses the same dims.
  - Memtile: in 4×256×2 = 2 KiB and out 2 KiB. Trivial.
  - Remainder planes (`planes % 4`) go in a rows=2/1 phase.
  - **Frame size is a separate lever.** Raise the frame from 1 pixel to `k` pixels (core L1 is 9216 B input / 512 B output declared, so `k ≤ 9216/pixel`). Do this only if M-A2 shows per-frame cost dominates. It changes the kernel's `pull`/`push` loop to an inner `k` loop with the same order, so it is numerically identical.
- **Planar, one-plane and strip-walker routes.** These stay single-worker in A2 only if they are tiny by construction; state the reason in a comment. Otherwise they get the same (plane × batch) split. Their measured share is not yet attributed, so list them in validation.
- **Contract:** each output bin's FP32 sum keeps its per-lane order inside one core. A plane never spans cores, so results are bit-identical.

### 1.3 `affine_word_copy.emit_affine_words` (NchwRaster, CrossRaster, Quadratic, affine boxes)

**Current state**
- **Workers:** 8 row-0 cores. Each phase's waves are dealt round robin to columns (`owned=waves[col::8]`).
- **Frame:** one wave covers `frames × words × 4 B`. Zero/halo boxes have 64-word (256 B) frames, one per raster pixel. The interior tile path uses `t` pixels per frame (≤ 8 KiB).
- **Handshakes:**
  - one lock pair per frame at 4 points;
  - per wave refill, `sync_shim_replay(wr)` (waits on the previous sink token, so there is no overlap) + `ring_progress` + `queue_ring` + `replay_shim`;
  - per phase, `start_dispatch` plus a completion (`local_completion` barrier or `complete`).
- **StyleNet steady case:** `halfword_copy:n_40_3_36_36_0_61677`, one dispatch, 68.6 ms, 8 895 words (`vecloss.4RcFvJ/style_net.log` step 5). It writes a 15.8 MB raster (61 677 rows × 256 B; 3 live channels of 128) at ≈ 0.23 GB/s.
  - Host enumeration (pure Python, no build): 5 interior tile waves, so only 5 of 8 columns get work.
  - 9 halo/zero boxes, mostly 64-word frames: 988, 1 008 and 864 frames per box, ≤ 7 boxes for 8 columns.
  - One tail zero sweep (261 × 960 words).
  - So a large part of the bytes are core-produced zero frames of 256 B, each with a full 4-point handshake.

**Change**
- **Partition.** Deal waves to `(col,row)`: 32 workers, `owned=waves[w::32]`. Same-geometry waves already share one template per phase.
  - The four rows of a column must run waves of the same shape (they do, per phase), with the same frame count. If `len(owned)` differs between rows of a column, the shorter rows take a rows<4 tail phase.
  - Memtile MM2S 0 sends lane ingress to row r with `PACKET_ROWS[r]`.
  - Each row's output goes to memtile S2MM r (out locks 2+2r/3+2r), and MM2S 1 drains 4 BDs per group.
- **Shim side.** One shim S2MM 0 must now write 4 *different* destination boxes (rows hold different waves). Options:
  - (a) A 4-BD chain on shim S2MM 0, one BD per row, each replayed by address patch. Per wave that is 4 patches per column, still constant in tensor size. Shim BD budget: 4 write + 4×`live` read ≤ 12 of 16.
  - (b) Give rows adjacent sub-boxes of one wave (split the outermost box axis by 4), so that one shim BD covers all 4 rows. This is the same idea as max-pool's slab split and is preferred where the box's outer axis divides.
  - Choose (b) when the outer count is ≥ 4, else (a). This is an implementation decision.
- **Zero/halo boxes.** These need no input. **Express them as DMA zero writes, not core work.** That is a design-quality decision to confirm, not part of the 32-core rule:
  - shim S2MM is fed from a memtile zero slot through MM2S 1 repeat; the memtile BD reads one zeroed slot repeatedly;
  - this removes the core and its per-256 B handshake, and the "worker" for those boxes becomes the 8 shim/memtile pairs;
  - until that is decided, the boxes are spread over 32 cores like the others.
- **Memtile budget:** `in` 8 KiB+4, `previous` 8 KiB, `out` 4×8 KiB (already declared as 4·FRAME). With 4 rows: in ×4 = 32 KiB and previous ×4 = 32 KiB → 96 KiB. Fits. Locks 0/1, 10/11, 2..9 as declared.
- **Core budget:** unchanged (8 KiB+4 in, 8 KiB out).
- **Contract:** destination words are disjoint (`AffineWords.__post_init__` rejects overlap), so work is order-free across workers. The preserved-boundary read-modify-write words (`preserve`) belong to one wave and stay with one core.

### 1.4 `halfword_copy.py` row-copy emitters (bind `cores[0][0]`)

| Emitter (line) | Workers | Frame | Waves/handshakes | 32-core change |
|---|---|---|---|---|
| `emit_halfword_copy` (~393) | 1 | ≤ FRAME 8 KiB (+4 B preserve word) | `count ≤ 64` frames per wave; one `ResidentDmaWave` launch per wave (replay); per frame 4 lock pairs, plus 2 more with `preserve` | Split each wave's `count` frames into 32 contiguous ranges, using `split_range`. The flat copy is pure word movement, so any split is valid. One shim per column reads the column's 4 consecutive sub-ranges in one BD (contiguous source and destination), and memtile MM2S 0 sends part r. Boundary preserve words stay on the worker holding that frame. |
| `emit_pair_assembly` (~462) | 1 | `n≤1023` words × 2 inputs | `dma.start`+`retire_drained` **per wave** (not resident). Waves = parity × ceil(rows/64) × ceil(words/1023), all named bounds | Split rows over 32 workers, with rows of a column adjacent. Convert to `ResidentDmaWave` replay (currently re-templated per wave, a transport-contract gap). |
| `emit_halfword_raster` (~506) | 1 | `rows×256 B` (≤ 8 KiB) | `dma.start`+`retire_drained` per wave; waves = ceil(logical/32/limit) + padding waves | Raster pixel rows are independent, so the 4 rows of a column take 4 consecutive frames of the wave (memtile group of 4). Pure padding waves become DMA zero writes (same decision as 1.3). Make it resident. |
| `emit_halfword_raster_replay` (~578) | 1 | as above | one resident template per mask class; per raster `start_dispatch` + `completion.launch` (a worker fence per raster) | As above, plus the per-raster completion becomes per (raster group × column). Bands are RTP values per raster, so rows of a column must share a raster: split the raster's frames across the 32 workers, not rasters across workers. |

`halfword_copy` `bind()` returns early for `row != 0`. Bind all rows, and replace `IDLE` with zero counts for every unused core. Memtile `out` is already 4·FRAME (one slot per row).

**DMA-only row copies (evidence, outside the named files).** `copy:rowcopy_*` and `parameter_pack:rowcopy_*` (`row_copy.emit_row_copy` → `copy_engine.emit_copy_blocks`) run core-less on **column 1 only** (shim1→mem5→mem3→shim1). One column has a ceiling of about 12.7 GB/s.
- StyleNet step 5: `parameter_pack:rowcopy` ×2 is 76 ms in a 227 774-word `npu_float_loss` dispatch.
- `copy:rowcopy_0c36…` appears in 14 `npu_chain.bwd` dispatches (70 ms inclusive).
- These dispatches are mixed, so per-copy cost is **not attributed yet**.
- They have no cores, so the target is 8 columns × 2 channels, not 32 cores. **Decision for the user:** include them in A2 as A2-e, or keep them in a separate item.

## 2. Max-pool residual cost: static estimate and measurements

**Static estimate** (from the `-dr` disassembly; one bundle ≈ 1 cycle, and elided `...` counted as 2-byte nops).
- **Calls in the forward tap loop:** `forward_lanes` in pair mode (lanes=8, VGG pool 1) calls out of line, **per tap**:
  - `halves` → `aie::detail::concat_vector_helper` → `vector_base::upd_all` lambda;
  - `order_key` → `bit_bits_impl_common` (scalar,vec) → `bit_bits_impl_common` (vec,vec).
- **Spills:** across those calls, `best`, `best_key` and `best_index` are spilled to and reloaded from the stack each tap (`vst x4,[sp,#-0x380]`, `vlda … [sp,#-0x300]`).
- **Per tap:** about 100 bundles in the loop body + 113 (halves chain) + 72 (order_key chain) ≈ **285 cycles**. One tap is 16 input elements, which gives **≈18 cycles per input element**.
- **Per pixel pair:**
  - `store_pixels` (out of line, 61);
  - index interleave and stores (~100);
  - two `first_input` calls (36 each);
  - `__modsi3` for `Ring(row % slots)` (not hoisted; called at 0x6b6, plus `__muldi3`).
  That is ≈ 300 cycles per 64 input elements ≈ **4.7 cycles per element**.
- **`push_forward` ReLU vector copy:** inline, ≈ 1–2 cycles per element.
- **Total:** **≈ 24 cycles per input element per core** for the forward pass.
- **Comparison with measurement.** Measured pool 1 forward is 19.7–29 ns per element per core. The AIE clock is not confirmed in this repo. At 1.0 GHz the static estimate gives 24 ns; at 1.5 GHz it gives 16 ns. The static compute estimate alone therefore covers roughly 55–120 % of the measured time.
- **Backward** adds `__divsi3` per input pixel (from `output_end` and `first_output`), `halves` per candidate, and `__modsi3`.
- **The kernel is the leading hypothesis. Not asserted until M-K and M-D below.**

**Fixtures.** Each variant runs at two sizes: VGG pool 1 (B8 C64 128²) and pool 3 (B8 C256 32²). Use 5 warm runs, median, one NPU process.
- Build the variants in a **separate fixture image**: extend `tests/run_max_pool_lanes_hw.py` with switches that exist only in the test build, not in production code paths.
- Also add an in-core cycle measurement: the core timer around `forward_packed`, written to an RTP or debug word, if the core timer is reachable. Otherwise use only time differences.

| ID | Variant (one knob) | If kernel compute dominates | If per-frame handshake / single slot dominates | If DDR short runs / index egress dominate | If wave fences dominate |
|---|---|---|---|---|---|
| M-K | Kernel repeated k=1,2,4 times per output row (same data, same DMA) | time ≈ k × compute; slope ≈ 20–30 ns per element | slope ≪ total, intercept large | small slope | small slope |
| M-D | Kernel replaced by an acquire/release-only stub (same frames) | time drops by > 70 % | ≈ unchanged | ≈ unchanged | ≈ unchanged |
| M-O | Same kernel at `-O2`, and at `-Oz` with `always_inline` on `order_key`/`halves`/`is_nan`/`half_mask`/`store_pixels`, Ring modulo hoisted. Record `.text` (16 KiB core budget) and stack | ns per element falls ∝ bundle count | no change | no change | no change |
| M-F | Frame size: force lanes 4 / 8 / 16 at the same total (C, iw chosen so all are valid) | ∝ elements, flat in frames | ∝ frame count | changes with run length (16/32 B); compare with M-D | — |
| M-W | Columns 1, 2, 4, 8 with the same sheets (`column_workers(columns=)`) | ∝ 1/workers | ∝ 1/workers | saturates toward the DMA table (16 B runs at 8×1: 7.9 GB/s read) | — |
| M-I | Forward without the index egress (`indices=nullptr`, I BDs dropped; test only) | −(index store share, < 10 %) | − about half the out frames | large drop if the 16.8 MB at 64 B runs is binding | — |
| M-G | Force `max_group=1` (one wave per sheet) against the current single wave | none | none | none | +per-wave cost × sheets; gives µs per fence |
| M-S | Memtile `in` depth 2 (memtile only; core unchanged) | none | drop if shim→memtile latency is exposed | — | — |

Then predict the 32-core time from M-K/M-D/M-W and compare it with the A2 result. Acceptance compares ns per element against the DMA table: pool 1 at 4 rows moves 64 B runs, with an upper bound of ~27 GB/s read at 8 columns.

## 3. Transport contract checks (every changed emitter)

1. **One resident template per column per phase.**
   - Rows are a memtile packet/BD dimension, not extra shim launches.
   - A row split must not create per-core shim tasks, except option (a) in 1.3: a fixed 4 BDs per column.
2. **Waves come only from named bounds:**
   - 64 shim iterations;
   - 1023 wrap;
   - 20-bit stride;
   - 4×256 ring visits;
   - L1/memtile frame capacity;
   - 16 shim / 48 memtile BDs.
   Each surviving emit-time loop carries its one-line bound comment (static-audit rule of 2026-11-22).
3. **Minimal per-wave refill:** address patch + queue push (`replay_shim`, `ResidentDmaWave.launch` replay). `emit_pair_assembly` and `emit_halfword_raster` currently use `dma.start`+`retire_drained` per wave and must move to replay.
4. **Waves must go down.**
   - 4 rows must not raise the wave count. Max-pool, adaptive and flat copy keep their shim wave structure, because rows are inside the group.
   - Record `lazy dispatch … words N` before and after at both sizes. Words must be ≤ today's (max-pool ≈ 9.1–9.7 k, compact raster 8 895) and independent of element count.
5. **No new fallback.** Unaligned `4·lanes` uses rows<4 phases with a stated reason, never CPU. Separately recorded: max-pool backward with host-uploaded dY still falls back to the CPU (plan line "Remaining gap"). A2 does not touch it, but must not widen it.

## 4. Validation

1. **Host:**
   - `tests/test_max_pool_stripe.py`: new tests for the row partition (every lane exactly once, row-lockstep groups, rows<4 phases);
   - `test_affine_word_copy`, `test_halfword_copy`, `test_halfword_raster_replay`;
   - an adaptive partition test;
   - BD/lock/arena budget assertions through `dma_resources` and `StageStorage` for all 4 rows.
2. **Pinned IRON:** `tests/check_max_pool_stripe_ir.py` at every zoo shape, plus the IR of the adaptive and copy emitters. Check that 32 cores are dispatched (or the stated reason), BD/sync counts, and that the static-audit loop comments are present.
3. **Hardware parity at two sizes, each bit-exact against the current design or the CPU reference:**
   - `tests/run_max_pool_lanes_hw.py` (6 cases + NaN dY + an affine case + a C not divisible by 4·lanes);
   - `tests/run_adaptive_sweep_columns_hw.py` (VGG B8, B1 plane split, B3/C384, plus planes%4≠0);
   - `tests/run_nchw_raster_columns_hw.py` (VGG B1/B8, B2 C64 odd rows, B3 C130, StyleNet `n,40,3,36,36,0,61677`);
   - a new flat/pair/raster row-copy fixture.
   For each, record ns per element, worker count and words at both sizes.
4. **§2 measurements M-K … M-S:** max-pool before and after.
5. **Combined regression** (`gates/combo.*` pattern):
   - VGG grads 22/22 at steps 1/4;
   - StyleNet 50/50 at steps 1/6;
   - AE 12/12;
   - dense H1;
   - steady dispatch totals against 1.56 / 0.56 / 0.49 s.

Keep "written / built / host-tested / hardware-passed" distinct in each report.

## 5. Sequencing relative to A1

- A1 is currently editing `loss_reduce_stream.py`, `float_loss.py`, `column_bias_nchw.py` and kernels. Any `_designs` edit changes the design identity and forces a full recompile. **A2 source edits start only after A1's gate has finished** (or is explicitly abandoned), and never during a running A1 gate.
- Host-only work can be prepared beforehand in a scratch branch without touching `_designs/`: §1 partition tests written against the proposed API, and the budget arithmetic.
- **Order:**
  1. the §2 measurement fixtures, run on the post-A1 design, because they need the current kernel;
  2. a single batched `_designs` edit for 1.1–1.4 (max-pool row split + kernel fix chosen from M-O; adaptive; affine/halfword);
  3. one recompile;
  4. host → IRON → hardware fixtures;
  5. combined regression.
- Shared files with A1: `split_transfers.start_dispatch` and `column_workers.py`, if A1 also generalizes to rows. Coordinate on one shared `row_workers(...)` owner (extend `column_workers.py` with a rows axis) so the engines agree.

## 6. Decisions for the user

1. **Zero/halo/padding output as DMA zero writes** (no core) in `affine_word_copy` and `halfword_raster`, rather than spreading core-generated zero frames over 32 cores. Recommended; it changes the engine design.
2. **DMA-only `copy`/`parameter_pack` row copies** (column 1 only): put them in A2 (spread to 8 columns) or in a separate item.
3. **Max-pool kernel flags.** If M-O shows `-O2` is needed, the policy "Entry points of one TU share one flag set" means either the whole max-pool TU goes to `-O2` (check the 16 KiB code budget), or the vector forward/backward move into their own TU. Either fits the existing `KernelSpec` policy (`-O2` where measured faster); listed only so the user is aware of it.

## Decisions (2026-11-26, parent; design-source choices within the approved plan, not plan changes)
1. Halo/padding zeros: produced by DMA (memtile MM2S zero padding or a DMA zero source), not by cores emitting zero frames. Must stay NPU-owned, resident and wave-bounded; host never writes zeros.
2. Column-1-only `copy:rowcopy` / `parameter_pack:rowcopy`: in A2 scope; spread to all 8 shims/columns (pure DMA, no cores needed). Attribute their cost separately first.
3. Max-pool compile flags: decided by the flag A/B fixture; prefer a separate `-O2` file for the vector loops if the whole file would exceed the 16 KiB core budget.
