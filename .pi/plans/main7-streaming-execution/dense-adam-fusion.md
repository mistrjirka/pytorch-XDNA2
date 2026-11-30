# Dense Adam fusion: BF16 G in, P/M/V + forward F + transposed D out

Approved item 4 of "Next steps approved 2026-11-26" (plan.md). This is the planning record (read-only investigation, 2026-11-26). Nothing here is written, built, host-tested or hardware-verified yet.

Paths are relative to the repo root. `D` = `xdna_train/_designs`, `N` = `xdna_train/_native`.

## 0. Measured problem (VGG11 B8, `~/.cache/torch-xdna2/gates/combo.XATyMj/*.log`)

| Dispatch | Streams | ms |
|---|---|---|
| `npu_adam.dense_update` FC1 | `float_loss:bf16adamwiden102760448` + 12×`adam:n8160_i0_o0_f0_d0` + `adam:n2432…` | 294–305 |
| `npu_dense_linear` FC1 fwd | `sample_stream…` + `adam:dense_pack_k25088_o4096_t0_j1_f2_v4096_p384` + `dense_b8_k392_n32_j1` | 223 |
| `npu_dense_linear` FC1 dX | `sample_stream…` + `adam:dense_pack_k25088_o4096_t1_j0_p384` | 215 |
| `npu_dense_linear` FC2 fwd / dX | `dense_pack_k4096_o4096_t0_j1_f2_v4096_p1024` / `…t1_j0_p1024` | 67 / 50 |
| `npu_adam.dense_update` FC2 | widen16777216 + 2×n8160 + n64 | 48–49 |

There is no split of the 305 ms between widen and Adam in the steady state. The only split on record is older: plan.md:305 (`gates/vgg59-pieces.pQIn1E`) gives "BF16 widen 1,098.968 ms, Adam windows 155.070 ms", but that predates the 8-column widen. Adam math over 103M values is therefore ~155 ms and **fusion does not remove it**. Kernel speed is item 2, a separate item. Task S0 re-measures the split.

## 1. Current flow, end to end

**G producer (dW).**
- `dense_linear_exec::BackwardExec::run` → `BackwardBuffers::lower` → `append_dw(…, interleaved=false)` (`N/dense_linear_execution.inc:62-85, 113-140`). The stream is `dw:map1x1_r…_c…_d…[_B][_p…]` (`D/program_streams.py:624-633` → `weight_update.dw_map_sequence`).
- G is compact BF16, `state_chunks × 2048 B`, in the dense chunk ordinal. `compact_gradient_buffer` zeroes the worker-padding tail (`dense_linear_execution.inc:102-111`).
- It is published as `p.grad` through `publish_gradient` → `DenseGradientValue` (`dense_linear_execution.inc:463-481`; `N/torch_xdna_device.cpp:5672-5691`). Tied terms are summed by `AddExec` (`float_loss bf16add`, `dense_linear_execution.inc:582-623`).

**Chunk order (state = G = P/M/V).**
- `WeightLayout::cell` (`N/dense_linear.h:82-88`) uses `dense_state_order::chunk(co,ci,K,O,panel)` (`N/dense_state_order.h`, `D/dense_state_order.py:21-24`): `chunk = panel_start·K/1024 + (ci/64)·(n/16) + (co−start)/32·2 + (ci/32)%2`, where n is the panel width (FC1 p384, FC2 p1024).
- Within a chunk, a 32co×32ci tile is stored as `[ci8blk][co8blk][ci8][co8]`.

**Widen.**
- Native: `optimizer_execution::DenseGradientHandoff` / `bind_dense_gradient` (`N/optimizer_execution.h:127-177`) and `append_dense_gradient_widen` (`N/torch_xdna_device.cpp:6399-6419`).
- Emitter: `emit_bf16_adam_widen_columns` (`D/float_loss.py:453-512`). It runs on 8 row-0 workers (`active=r==0`, :465). It writes FP32 G into the first 4096 B of each 10240 B state chunk (`dims=((n,10240),(8,512),(512,1))`, :500). The kernel is `bf16_adam_widen_stream_frame` (`D/float_loss_kernel.cc:291`).
- Its only users are dense paths and tests (rg `bf16_adam_widen`).

**Adam.**
- Native loop: `N/torch_xdna_device.cpp:7101-7186`.
  - It optionally runs dense ingress on the first step (`initialize`, :7152-7166).
  - It then runs the widen and one `adam:n{≤8160}_i0_o0_f0_d0` stream per `flat_windows` window (:7171-7179).
  - It submits `npu_adam.dense_update`.
- `next` is a fresh state BO each step (:7140-7143), so P/M/V are never written in place. `finish_dense_state` (:6593-6613) publishes P/M/V `StateFieldValue`s on `next`.
- The windows exist because `kFlatMaxChunks = 32·255` (`N/adam_layout.h:118-133`): core/memtile rings are one BD chain repeated ≤255 times. This makes ⌈chunks/8160⌉ submissions, so the stream count grows with tensor size. That is a streaming-rule violation the fused engine removes.
- Emitter: `weight_update.adam_program`/`adam_sequence` with cin=cout=0 (`D/weight_update.py:503-543, 709-727`). Chunks are dealt round-robin: round r gives core (col,row) chunk 32r+4col+row.
- Kernel: `adam_chunk` (`D/adam_kernel.cc:279-289`). Its input is `[G fp32 | P | M | V]`, and `adam_moments` does `round32(load fp32 G)` (:257). Since G is already BF16, reading BF16 directly is bit-identical.
- Core frames: `CORE_PLAN` "state" = `in` IN_OBJ×2, `out` OUT_OBJ×2, `params`, stack 0x2000 (`D/weight_update.py:49-58`). Memtile frames: `in` 4·IN_OBJ×2, `out` 4·OUT_OBJ×2.
- The shared-image binding is `optimizer_engine()` (`D/shared_engines.py:164-204`): `emit_shared_adam` then `emit_pack` on the same frames. RTP word 2 = `PACK_ONLY` selects pack-only dispatches (`D/adam_engine.py:46-57`).

**Packs.**
- `dense_linear_exec::Exec::run` (`N/dense_linear_execution.inc:286-457`, `run` from :350):
  - It resolves the P owner (`adam_engine::state_field_input`, :358), or the cached compact-ingress state `wa->dense_p` (:362-367), or a fresh ingress (:403-404).
  - Then **every call** allocates `packed = acquire_npu_out_fresh(plan.weight_bytes())` (:388) and appends `append_pack` (:392; key builder `append_pack` :150-176).
- Emitter: `emit_dense_pack` / `DensePack` (`D/dense_weight_pack.py`, routed at `D/program_streams.py:644-651`). The core runs `pack_half` (`D/adam_kernel.cc:144-192`) in mode 0 (F) or mode 1 (D, in-core `aie::transpose` 8×8, :163-164), then `quantize16` (bfp16ebs8).
- The panel path uses `rows = 2` (`dense_weight_pack.py:144`), so only 16 of 32 cores work. Bias objects come from `bias_phases` (:60-101), a single worker per phase.

**Persistence.**
- F/D are **not cached**. They are rebuilt for every forward and every dX dispatch and released after use (`Buffer packed{acquire_npu_out_fresh…}`). The combo log shows a `dense_pack` stream in every `npu_dense_linear` dispatch.
- Only the BF16 ingress state of an initial compact weight is cached (`wa->dense_p`, :434-437).
- `StateFieldValue` already has a slot for version-bound packed variants: `parameter_packs` (`N/torch_xdna_device.cpp:5649-5653`, conv weights only).

**Native planning.**
- `step_planner.inc:3253-3268` builds `DenseRequest`. A failed dense plan is swallowed by `catch(...) {} continue;`, and the parameter then takes the host optimizer (comment :3220-3221). This is an existing silent path; see §6.
- `step_planner.inc:393-396` declares `float_loss transport` + `adam` for dense.
- `assign_optimizer_images` expects two dense programs (`dense_widen_program`, `dense_update_program`, `N/torch_xdna_device.cpp:13085-13098`; `optimizer_execution.h:323`).

## 2. Can F/D persist as Adam-written resident buffers? Yes.

**Key algebra (verified against `DensePack.offsets`, `dense_weight_pack.py:124-137`, and `WeightLayout::p_chunk`, `dense_linear.h:92-102`).**

A *quad* is one 64co×64ci square (a = co64 index, c = ci64 index). It is 4 **consecutive** state chunks: `chunk(c,a,k) = pstart + c·(n/16) + 4·(a−a0) + k`, with k = co32tile·2 + ci32half. That is exactly the chunk order `pack_half` reads (mode 0 at `((n16>>1)*2+(k8>>2))`, `adam_kernel.cc:155-158`). One quad's updated P is the input of:
- **F half** (mode 0): object `(a//2)·(K/64 + j) + c`, half `a%2`. Byte address `((a//2)(K/64+j) + c)·9216 + (a%2)·4608`.
- **D half** (mode 1): object `(c//2)·(O/64) + a`, half `c%2`. Byte address `((c//2)(O/64) + a)·9216 + (c%2)·4608`.

So one core holding one quad's updated P (8 KB) can emit both its F half and its D half. No other core's data is needed. The F/D object ABI does not depend on panel (`dense_weight_pack.py:146-147`). For FC1, F is 32·393·9216 = 115.9 MB and D is 196·64·9216 = 115.6 MB.

**Proposed fused stream `adam_dense_adam_k{K}_o{O}_j{j}_p{panel}`** (new emitter `D/dense_adam_fused.py`, all 32 cores).

*Work split.*
- One quad per core per round.
- In a column, rows take strips of one parity: `c = 2(4m + r) + s`. This keeps every per-row offset affine:
  - PMV row stride: 2(n/16) chunks.
  - F row stride: 2·OBJ.
  - D row stride: (O/64)·OBJ.
- The shim iteration axis walks co128 blocks b within a panel:
  - PMV: +8 chunks.
  - F: +(K/64+j)·OBJ. For FC1 this is 905,472 words, under the 20-bit limit of 1,048,575.
  - D: +2·OBJ.
- The F address is not affine in a (it depends on a%2). Each chain therefore covers the quad pair (a, a+1).

*Per-column DMA.*
- Shim MM2S0 PMV in: `(8,2560w),(4,row),(1536,1)` + iteration.
- Shim MM2S1 G compact: `(8,512w),(4,row),(512,1)` + iteration.
- The memtile receives `in` on S2MM4 and `second` on S2MM5. MM2S0 sends PMV and G frames in lockstep with packet headers into the cores' two slot rings. This is the proven `emit_bf16_rows` pattern (`float_loss.py:509-575`, comment :554), here with `PACKET_ROWS[r]` for 4 rows as in `dense_weight_pack.py:247-250`.
- Core out ring legs per pair: PMV×4, F, D, PMV×4, F, D.
  - The memtile `out` ring uses mixed leg lengths, 6144 B for PMV and 4608 B for F/D. Depth 2 and period 12 are compatible.
  - The shim S2MM0 chain has 6 BDs: PMV(a), F(a), D(a), PMV(a+1), F(a+1), D(a+1). Each has 2–3 dims plus iteration.
- Shim BD budget: 6 S2MM BDs (not double-buffered) + 2×2 MM2S BDs = 10 of 16.
- Waves are `ResidentDmaWave` replays (address patch + queue push), as in `dense_weight_pack.py:281-315`. Trip count is ⌈strips/(2·32)⌉ per panel per parity, a named bound. There are no `flat_windows` submissions.
- The alternative mapping (rows over a, iteration over c) needs either a period-4 strip count or a 4-dim D pattern. Stage 1 checks both mappings with the address simulator before any compile.

*Ports* (5 physical ports × 16 regions of 256 MiB, `N/instruction_binding.h:11-16`):

| Port | Contents |
|---|---|
| 0 | S_in (FC1 1.03 GB; the existing dense pack already reads this size through one port) |
| 1 | controls (region 0) + G compact (another region; the multi-region convention is used at `dense_linear_execution.inc:169-174`, `torch_xdna_device.cpp:6389-6391`) |
| 2 | S_out (`next`) |
| 3 | F |
| 4 | D + completion region (`program_streams.py:737-761`) |

If D or F is 256 MiB or larger, the stream fails explicitly.

*Bias objects (j1).* The bias is stepped by the flat arena, not by dense Adam. The fused engine **skips** the bias slots, object `(R)` per block. Forward then runs a bias-only `DensePack` stream: the existing `bias_phases` (`dense_weight_pack.py:60-101`) under a new key `…_bonly`. It is tiny by construction: ≤ O/64 halves with a single worker, and needs a comment saying so. It reads format 1 or 2 exactly as today (`dense_linear_execution.inc:375-389`).

**Ownership and invalidation (native).**
- The dense update allocates F/D at real sizes. Today `f`/`d` are 64-byte placeholders (`torch_xdna_device.cpp:7147`).
- `finish_dense_state` attaches `{forward, dx, j, order}` to the **P** `StateFieldValue`, as a new member next to `parameter_packs`.
- In `Exec::run`, if the owner has a matching pack, bind it and skip `append_pack`. Otherwise keep the current ingress+pack path, record an explicit reason, and increment a counter (e.g. `dense_pack_rebuilds`).

| Case | Behaviour |
|---|---|
| First step, forward/dX before any Adam | no state yet → ingress+pack (unchanged). The first Adam (`initialize` path) produces F/D. |
| User writes the weight (`copy_`, `clamp_`, `load_state_dict`) | allocation stamp changes → `state_field_input` returns null (`torch_xdna_device.cpp:5781-5786`) → rebuild path; F/D die with the old version |
| `load_state_dict` on optimizer M/V | `dense_state_input` fails → `initialize` from compact P/M/V |
| Non-Adam optimizer (SGD, amsgrad, maximize: `optimizer_plain` false) | no dense Adam → per-use pack remains. This is a known limitation; record it, do not hide it. |
| Consumers that disagree on j (a j0 forward and a j1 forward of one root) | decision D2 |
| Consumer with a different fold/order | already skipped today (`dense_linear_execution.inc:359-360`), unchanged |
| Two forwards of one version | both read F; the bias-only writes are identical (idempotent) |

## 3. BF16 G consumed by the kernel, not by DMA

DMA widening is impossible. BD addressing is in 32-bit words, so a DMA cannot place a halfword into the high half of each FP32 word.

**Kernel change.** Add a new entry point `adam_chunk_g16(const bfloat16* pmv, const bfloat16* g, bfloat16* out, const float* prm, bfloat16* p_copy)` in the **same** `-DADAM_ONLY` translation unit.
- `declare_kernels` gives specs with identical flags one shared object (`D/kernel_declarations.py:46-50`), so `adam_parameter`, `mul32`, `store32` and similar helpers are shared.
- It needs only a BF16 variant of the noinline `adam_moments` (`load32(g)`, which is exact).
- After `store32`, it copies the rounded P 32 lanes at a time into `p_copy + slot·1024`. Copy from the stored BF16, never from the FP32 tile, so the pack sees exactly the bits that go to state.
- `pack_half` is reused unchanged.

**Stage.**
- Add `emit_dense_adam` in `D/adam_engine.py`: for each quad, 4× `adam_chunk_g16`, then `pack_half(quad,out,0)` and `pack_half(quad,out,1)`.
- Add a new dispatch kind (RTP word 2, next to `PACK_ONLY=-4`), bound in `optimizer_engine()`.

**L1.**
- Add `second` (1024 BF16 ×2) and `quad` (IN_OBJ, the type `pack_half` declares) to `CORE_PLAN` "state". The arena goes from ~32.8 KB to ~46.8 KB, plus 8 KB stack, below 65536 (`stage_storage.py:12-33` checks this).
- Memtile `second` is 4·2 KB ×2.

**Code size (measured, not assumed).**

| Item | Size | Source |
|---|---|---|
| Linked state-only image (`4ae5c1edd317e327`, design `3e213f41ee0ff6eb`) | 7072 B per core (8272 on (0,0)) | `~/.cache/torch-xdna2/programs/<design>/<request>/program.resources.json`, `code_limit` 16384 |
| `adam_chunk` TU | ≈3.1 KB (`adam_moments` 0x420, `adam_parameter` 0x500, entry 0x120, `mul32` 0xd0, `store32` 0xa0, `round_bits32` 0x90) | cached external objects |
| `pack_half` TU | ≈2.35 KB (0x620 + `quantize16` 0x300) | cached external objects |
| Expected growth | ≈+1.2–1.5 KB (one `adam_moments` variant + entry + copy) + the stage branch | estimate; S2 must measure it |

- Unions already at the limit: `d018e64dd66f1284` (window copy + state + float_loss transport) = 16384, and `2ba062bcee5baabd` = 16352. Growth there will trigger the approved automatic splits.
- Removing the widen removes the need for `float_loss transport` in the dense optimizer submission (`step_planner.inc:393-396`).
- The `bf16_adam_widen` mode/kernel has no other user and can be deleted, which shrinks `float_loss`.

## 4. The transpose: core, not DMA

D is BFP16 with shared exponents along the reduction axis, which is co for D. Exponent groups must be formed after transposing: "A DMA transpose of BFP is incorrect" (`N/dense_linear.h:89-91`). `pack_half` mode 1 already transposes 8×8 blocks in-core (`adam_kernel.cc:162-165`).

DMA only **places** halves:
- The existing transposed pack bd is `((n,dt),(count,OBJECT_WORDS),(2,piece),(piece,1))`, with dt = block_stride (`dense_weight_pack.py:170-181`).
- The forward bd is `((n,OBJECT_WORDS),(count,block_stride),(4,piece),(piece,1))` (:156-167).

In the fused stream the same placement becomes the D(a)/F(a) BDs of §2. The pack's `piece` split (2×1152 words) is not needed there because each half leaves the memtile as one 4608 B leg.

## 5. Tests

**Existing coverage.**
- `tests/test_dense_weight_pack.py`: emitted-command simulator (`DenseCommands` from `test_dense_window_stream.py`) and replay probe.
- `tests/test_dense_widen_columns.py`: becomes obsolete. Delete it with the widen.
- `tests/test_dense_linear_plan.py:109` asserts `bf16adamwiden131072` and must be updated. `test_dense_cold_ingress.py:61`, `test_program_catalogue.py:46`, `test_bf16_rows_stream.py:332-348` and `test_kernel_object_registration.py:87` reference the widen.
- `tests/_dense_resident_cost.py`, `_dense_pack_cost.py` and `check_structural_cost.py:585,1844` are static-audit formulas. Add the fused key.
- `tests/run_adam_hw.py`: conv Adam P/M/V plus byte-equal F/D against a ported host packer (`conv_pack.cpp`). Use it as the bit-identity regression for the shared TU, comparing `--dump` before and after.
- `tests/run_dense_linear_hw.py` (H1, k25088 o192):
  - `require_dense` asserts "exactly one fresh pack" before every reader (:30-43), which must change.
  - `run_image_linear_updates_hw.py` provides tolerance and stale-P oracles. Its stale-P norm test (:166-171) would catch a stale F/D.
- There is no `dense_read_grad` in the tree. The closest checks are H1's "old gradients" (saved aliases, :172-175), `test_dense_deferred_materialization.py` and `test_dense_gradient_mutations.py`.

**New tests.**
1. Host, `tests/test_dense_adam_fused.py`, using the address simulator. Shapes: FC1 (k25088 o4096 j1 p384), FC2 (k4096 o4096 j1 p1024), FC3 (k4096 o100 → 128, j1), H1 (k25088 o192), plus a ragged panel tail and a ragged strip count. Assert:
   - each state chunk's PMV is read once and written once;
   - each F/D half is written once, from the quad and mode `DensePack.offsets` implies;
   - bias slots are untouched;
   - dims ≤3 + iteration ≤64; strides ≤ 2^20−1 words; ≤10 shim BDs; ≤4×256 queue;
   - wave count equals the named-bound formula;
   - no write lands in the completion region.
2. IR: emit and verify MLIR at the four shapes; record BD counts and instruction bytes (must be ≪1 MB and bounded).
3. Native (C++ asserts in the `test_dense_linear_plan.py` style), covering:
   - fused handoff, port and region sizes, zero-padded G tail;
   - explicit failure for F/D ≥256 MiB, stride overflow without a split, and mismatched order or j;
   - pack ownership on the P `StateFieldValue`, invalidated by stamp.
4. **Strict hardware A/B: `tests/run_dense_adam_fused_hw.py`** (new). Use random BF16 P/M/V/G including ±0, subnormals and wide exponents, at H1 geometry and FC2 geometry, for 3 steps chained (Adam, then AdamW).
   - A = widen + flat Adam windows + `dense_pack` t0 j1 + t1 j0.
   - B = fused + bias-only pack.
   - Assert P/M/V **bit-identical** and F/D **byte-identical**. Also check the bias slots and the padding chunks.
   - Record ns/element at two sizes and the worker count (32).
5. H1 update. After the first Adam:
   - no main-phase `adam:dense_pack_` before readers (only `_bonly` before j1 readers);
   - exactly one fused stream in `npu_adam.dense_update`;
   - no `float_loss:bf16adamwiden`;
   - `dense_pack_rebuilds` = 1 per direction (cold) then 0;
   - numerics and stale-P oracles unchanged.
6. VGG 4 steps (`gates/vgg-densefuse.*`): grads 22/22 within bound at steps 1 and 4; steady per-dispatch times for FC1/FC2 update, forward and dX.

## 6. Risks and explicit failure cases (no silent fallback)

**Exactness.**
- The pack must read the stored BF16 P (`store32`), not the FP32 tile.
- `pack_half` expects 4 chunks at stride 1024 plus a declared 5th-chunk filler (`adam_kernel.cc:139-146`).
- The A/B fixture is the gate.

**Peano.** The 32-lane wide-PHI and register-bank asserts (`adam_kernel.cc:209-212`) argue for keeping branches out of loops: a separate noinline `adam_moments_g16`, no in-loop select on the format.

**Code and union splits.** Measure in `program.resources.json`. Expect more splits only in unions that already sit at 16 KB.

**Memory.**
- F+D add ~231 MB resident per FC1 version, up to 2× during the step while old and new versions coexist.
- State remains 10 KB per chunk, and its FP32 G prefix becomes dead storage (411 MB for FC1). Shrinking state to 6 KB per chunk is a **plan change** (state layout) and needs the user. It is not part of this item.

**DMA limits.**
- F iteration stride (K/64+j)·2304 words requires K ≲ 29,100. Beyond that, use iteration 1 and more waves, as in `dense_weight_pack.py:157-158`, rather than failing.
- D/F ≥256 MiB → explicit `ValueError` / `invalid_argument`.
- 64 shim iterations and the 4×256 resident queue (`dense_weight_pack.py:296-306`) bound each wave.

**Mixed-length memtile legs.** The ring helper is untested with unequal legs. The host simulator plus the hardware A/B cover it.

**In-order NPU queue.** Writing bias slots into a shared F assumes submissions retire in order. Verify against `submit_weight_update` and the event executor before relying on it; otherwise the bias pack writes a fresh F copy (D3).

**Existing silent paths found.** These are not introduced here but must not mask fused failures.
- `step_planner.inc:3264`: `catch(...) {}` + `continue` → host optimizer for the dense root. Fused-specific geometry limits must throw from a place that reports, not inside that catch.
- The cold rebuild path must log a reason under `XDNA_LAZY_GRAPH_DEBUG` and increment its counter.

**Speed.** Fusion removes the widen (~150 ms by the old split) and both FC1 packs (~200 + 215 ms). It keeps Adam math (~155 ms) plus pack compute per quad. `pack_half` cost per half is unmeasured; S0 measures it.

## 7. Ordered tasks

| # | Kind | Task | Done when |
|---|---|---|---|
| S0 | hw, measure | (a) Single NPU copy test reading 8 B/value and writing 8.25 B/value at FC1 size, giving the bandwidth lower bound for 16.25 B/value fused vs ~28.25 today. (b) Split FC1 widen vs Adam windows vs pack (isolated streams). (c) `pack_half` ns per half. | numbers recorded in plan.md |
| S1 | host only | `D/dense_adam_fused.py` spec + wave/address planner (both mappings) + `tests/test_dense_adam_fused.py` simulator test (§5.1). Pick the mapping. | host tests pass, no compile |
| S2 | design-source (one batched recompile) | Kernel `adam_chunk_g16` (+ P copy); `emit_dense_adam` stage and dispatch kind; `CORE_PLAN`/`MEMORY_PLAN` frames; emitter; `program_streams.py` routing and key; bias-only `DensePack` key; remove the widen mode/kernel/emitter; static-audit formula | IR check (§5.2) passes; linked sizes recorded |
| S3 | hw | `tests/run_dense_adam_fused_hw.py` A/B (§5.4) | bit/byte identical; ns/element at 2 sizes, 32 workers |
| S4 | native | DenseUpdate fused handoff (replaces `DenseGradientHandoff::stream`); optimizer loop `torch_xdna_device.cpp:7101-7186` → one fused stream; `step_planner.inc:393-396` and `assign_optimizer_images` with one dense program; P `StateFieldValue` packs; `Exec::run` reuse + bias-only + counter; explicit failures | native build; C++ and host tests (§5.3) and updated widen tests pass |
| S5 | hw | H1 with the updated `require_dense` (§5.5) | PASS |
| S6 | hw | VGG 4 steps (§5.6), AE regression | grads in bound; FC1/FC2 times recorded |

Order: S0 ∥ S1 → S2 → S3 → S4 → S5 → S6. S4's native work can start after S1 fixes the stream key and argument ABI; it is validated only after S3.

## 8. Decisions for the root

- **D1:** Leave the dense state layout at 10 KB per chunk, with the G prefix unused. Recommended; changing it is a plan change.
- **D2:** Consumers that disagree on the bias flag (j) for one root: produce the majority F and let the minority rebuild per use with a counted reason, or fail explicitly. Recommended: counted rebuild. The zoo has no such case.
- **D3:** Bias-only pack at forward into the shared F (recommended, tiny) vs. a separate bias-carrying F copy per forward.
- **D4:** Non-Adam optimizers keep the per-use pack. This is a known limitation, recorded and not hidden.

## Status

2026-11-27 — Production dense Adam fusion, isolated H1/FC2 A/B, integrated H1, and combined regressions passed. FC1 bounded-band zero-G smoke exited 0; strict chained bit/byte A/B passed at H1 and FC2. The production -O2 engine reads compact G, publishes stamped F/D, leaves the 10 KB state layout unchanged, and runs in one steady numerical submission. Bias-only, minority forward, and user-write invalidation were checked on integrated H1. The final VGG/StyleNet/AE/H1 gate passed, with unchanged CPU fallback counts and no host chains or journal delta. The observed image audit verified 49 links and 11 capacity conflicts handled by the catalogue; eight of the 12 fused candidates link. Same-machine FC1 Adam + forward + dX ABBA medians: 755.655→287.886 ms (detailed words, counts, memory and spreads in `plan.md`). Strict FC1 raw A/B, individual `load_state_dict`/non-Adam hardware fixtures, and removal of the legacy widen compiler path used by A/B remain open; the legacy path is not used by native dense Adam. Dense row-egress and K4 fan-out remain unchanged.
