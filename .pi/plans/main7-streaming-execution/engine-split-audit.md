# Engine split audit: A2 combined-final zoo

**Split `float_loss+transport` first.** BF16 Adam widen is the clearest case: roughly 3–5% of that engine’s code on the core that also owns its other modes. Attach widening to optimizer ingress (or remove it when A3 replaces the route); attach column bias and dW compact to dW where the original data and order are available. Next, separate the row-map and stream-reduction providers in `float_reduce`; retain data-configured operations *within* the resulting rows engine. `parameter_pack` also has a small bias-only path next to a much larger generic packet processor. None of the seven failed unions has a verified post-change fit.

## Evidence and accounting

- Scope: `~/.cache/torch-xdna2/gates/a2-pool-cost.8pfxNz/combined-final/`, design `afdfd8e43e8e1ba9`. `image-audit.tsv` has 45 requests: 38 pass, seven exceed 16,384 B; `image-audit.err` is empty. `audit.py` draws from earlier zoo runs and adds explicit probes as well as current recipes. The 45 are **not** 45 images that all dispatched in the current logs.
- Only the **seven rejected requests** retain `main_core_0_2.elf` and `input_with_addresses.mlir` in the supplied relink tree (two stack attempts per request). Successful directories retain resource receipts and xclbins, not the `.prj` trees. Same-identity runtime cache has additional copies of some rejects, but no matching successful core-0,2 ELFs for the 38. Receipts give `code_end` per core, not function symbols. Measured reference ELFs from sibling pool/copy fixtures are marked separately. No compilation, code execution on the NPU, or changes to design sources.
- For the seven rejects, use the `.image.stack64.prj` copy and match `llvm-nm -S` function ranges to AIE `llvm-objdump -d` `jl #0x…`/tail-jump targets. `core_0_2` is aliased by `main` in the disassembly. Map basic blocks with the MLIR selector, RTP loads, loop and branch structure. Bodies are 3,408–7,584 B across those seven (not established for all 45). Take the set union of symbol-sized reachable helpers, not the sum of per-entry closures. Since disassembly alone does not prove dynamic coverage, a closure includes unselected kernel branches, and mode body spans include nearby control/padding. Fractions below are **static footprint estimates**, not instruction counts; `≤` uses a whole dispatcher/closure as a generous envelope for the named opcode. Shared helper fractions are not additive. Small per-core variations can be large for asymmetric engines: `float_loss` includes singleton transport blocks at `(0,2)`, not on all 32 cores. Fit tests must check the maximum across all cores and 64 KiB data, not only `(0,2)`.
- `shared_program.py:130,174–180` selects one engine per stage with a per-core mask; the linker still sees all emitted paths. A `range_(RTP)` with zero iterations skips work, not code. `window` is a catalogue bundle of already separately selected inner engines, not evidence of one monolithic runtime operation. `copy` is DMA-only; distinguish it from `window/copy` and `halfword_copy`.
- Dispatch sources: `lazy dispatch … words …: …` in the four named logs. V = VGG11, S = StyleNet, A = autoencoder, H = dense H1. Image associations in the appendix use matching replay-path entries or an unambiguous cached stream `.bin` key / co-key intersection. These are positive associations only; ambiguous keys are not assigned. A rejected relink is never evidence of a successful dispatch under that relink. `—` means unmeasured or no matching key as indicated, not zero bytes.

## Per-engine and mode attribution

### `float_loss` (`frame` and `transport` are already recipe fragments)

Reference `7e8619…` (`copy + float_loss[frame,transport]`): 6,320 B body + 10,416 B reachable kernel/helper union = 16,736 B of the 16,880 B core image. Accounting cuts in the `core_0_2` address space: binary full/tail `0x80–0x3f0` with add/threshold branches; widen near `0x3f0–0x520`; singleton raster `0x520–0xc00`; combine/drain `0xc00–0xef0`; compact `0xef0–0x1160`; frame near `0x1220–0x1300`; NCHW leaf `0x1350–0x14e0`; parallel raster `0x14e0–0x17d0`. Dispatch/setup residual is not assigned to a mode. Cross-check: entries `0x422→bf16_adam_widen_stream_frame`, `0xcc4→bf16_column_sum_nchw_combine`, `0x1260→float_loss_frame_kernel`. The matching MLIR calls show the RTP-gated `p[5/6]`, `p[8]`, `p[9/10]`, `p[21/25/39]`, `p[31]` and `p[0]==-1` paths (`float_loss.py:130–292`).

| Mode | Body span estimate + kernel closure, B | Confirmed zoo mode | Active footprint in reference | Decision |
|---|---:|---|---:|---|
| BF16 add | ≤880 + 992 (entry 336) | No named add key | ≤11% | Split generic row add from transport; lower to rows op when possible |
| BF16 threshold backward | ≤880 + 256 | Threshold nodes recorded, no named standalone `float_loss` threshold dispatch | ≤7% | Attach to backward tile publication or consuming ingress if mask and original dY are available; keep a narrowly linked fallback otherwise |
| BF16 Adam widen | ~304 + 128 | V 12, H 2 | ~3%; ~4% in a transport-only variant before shared control | Attach/remove via A3; not a general loss-engine mode |
| Raster column sum | ~2,464 + 2,800 (both singleton and parallel branches charged) | A 8 raster, 0 dense-style grouped keys | ≤31%; one raster path is smaller | Attach exact sum to dW where legal; specialize the residual bias route |
| Ordered compact NCHW leaf + combine/drain | ~1,136 + 2,784 | A 4 compact; multiple stages within one dispatch | ~23% | Same bias family; use exact dW attachment or residual specialized provider |
| dW compact | ~624 + 560 | No named key | ~7% | dW egress; leave separate only for a real late consumer/layout boundary |
| Legacy frame | ~224 + 5,968 (entry 2,592) | S `float_loss:n1`, 170 stage-key occurrences in 67 dispatch lines | ≤37% in combined variant; frame-only has no unrelated transport loops | Keep frame separate; fold its supported loss operations into the approved rows model over time |

The reference fractions charge the full combined engine; actual transport-only variants exclude frame. The cache entries for `a36fd1…` contain four BF16 widen streams and no bias/frame transport streams, and one of those streams (`bf16adamwiden6422528`) is unique to that image and dispatches twice in H. This is a live example of the anti-pattern, independent of the rejected proposals. `63661b…` has cached bias and widen streams, so a split there must allow both providers to coexist if the planner needs them. In `2ba062…` the non-widen transport closure is 5,296 B exclusive of Adam/pack/ingress and widen; `9f6c21…` has 4,640 B exclusive of `parameter_pack` and widen. Those numbers count kernels/helpers **before** removing their control loops. `7e8619…` has 4,992 B reachable exclusively from the frame family; it cannot be credited if the union needs the frame. The same reference has 480 B exclusive to compact plus ~624 B of its body span. Add/threshold use the same `binary_frame` transport; do not multiply its cost or insist on separate transfer protocols.

### Float rows and other float engines

| Engine / mode | Body + kernel evidence, B | Zoo evidence | Per-dispatch footprint / decision |
|---|---|---|---|
| `float_reduce[cast]`: cast only | Successful recipe, no ELF. `loss_cast_frame` closure 1,280 in mixed builds; standalone has its own single loop | Both cast directions in S/A; cast-only association A `e096f0…` | No unrelated mode body; **keep as fallback**, attach to egress/ingress where format, exact rounding and other observers permit |
| Mixed `float_reduce`: true streaming reduce | ~1.2–1.5 KiB of body on `1197bd…`, 6,032 kernel/helper closure | A `m2`; S/A `reduce_n` keys include maps too | ≤~60% of mixed reduce code (~12.8–13 KiB including map/dispatcher); no evidence of 10% for the *family*; individual opcode smaller |
| Mixed `float_reduce`: float map, seeded map, cast and sigmoid/ReLU | ~1.2–1.5 KiB of body, 7,392 closure on `1197bd…` or 6,368 on `39d8d8…`/`db04b8…`; cast entry/helper 1,280 is included in map | A `m7` and `sigmoid_*`; S `m11/12/13/15`; S/A `cast_*` | Map family ≤~69% on `1197bd…`; a cast alone ≤~22% charging its whole outer map loop and the cast closure, not the other map opcodes. Split map vs true reduce at link admission; attach casts/activations. Keep data-selected pointwise ops rather than making one image per opcode |
| Mixed `float_reduce`: BF16 blocked, norm, stats, edge | Source-only; no matching fragment in the 45; blocked controls an extra `scf.if` and stash | Not established here | Keep streaming reductions in their own selectable family; gate unrelated lowering paths at link admission; no byte claim |
| `float_mean`: start/accum/tail | `39d8d8…` mean adds 688 B of `core_0_2` relative to `1197bd…` (variant and layout also differ); 32+224 B direct, 2,816 closure | S `mean_*` (6 lines) | One accumulator path; keep; consider shared streaming reduce if exact semantics and code shrink hold |
| `float_elementwise`: frame | One small port loop, ~0.2–0.4 KiB in overflow references; 1,360 direct, 7,712 reachable on `1197bd…`; 4,784 exclusive of that mixed reduce | V 4, S 12, A 4 lines `npu_float_loss` | Frame call is common; individual internal opcode footprint unmeasured. Future rows-engine lowering, not a new discrete engine for each expression |
| `float_bn`: tracked running stats | Successful `ac1344…`, no ELF; init/process loops for one related operation (`float_bn.py`) | S 96 `tracked*` | Keep; no low-use bundle shown |
| `float_ce_log[rows]`; optional sweeps; `float_ce_nll` fitted/indexed; legacy `float_ce` | Log rows linked in `20440a…`; no corresponding ELF, NLL/legacy absent from these 45 | No explicit CE-keyed dispatch in supplied lines; a dense stage is associated with `20440a…`, not proof of CE mode | Preserve existing fragment selection; follow 042 (per-row op list + max/sum etc.), not a proliferation of model-specific CE engines |

`1197bd…` corroboration: `loss_reduce_step` at `0xa6/0x216/0x396/0x416`, finish at `0x4dc`, map at `0x756/0x97c`; begin is out of line at `0xcb6`. Cast in mixed images is reached *inside* `loss_map_frame` (`float_loss_kernel.cc:172–180`), so the presence of an exported cast symbol is not a separate selected engine and an `nm` size alone is not a cast saving. `2babdc…` interleaves reduce and copy blocks; treating consecutive symbol addresses as an engine boundary would misattribute them.

### Packing, window, pool and copy

| Engine / mode | Body + kernel evidence | Zoo evidence | Per-dispatch footprint / decision |
|---|---|---|---|
| `parameter_pack`: forward bias packet | `db04b8…`: sub-KiB branch (~0.4–0.6 KiB from selector to bias calls/exit), entry 736 B, closure 1,504 B; only 736 B exclusive of other linked roots | V/S/A `bias_v…` | ~20–30% of pack's code in the example, neighboring flat packet processing is inactive. Separate at link admission, preferably attach to forward parameter prologue when weights/bias already flow there; preserve reuse across readers |
| `parameter_pack`: rowcopy, state/gradient ingress, field and ordinary parameter pack | `pack_flat` 3,200 B direct / 5,120 closure on `db04b8…`, another sub-KiB loop; both pack closures union to 5,856 B (same in `9f6c21…`) | S/V/A/H; `rowcopy`, `c…`, `field_v`, `field_gradient_v`, `row_gradient_b` | Flat family ~80–90% of pack footprint; opcode-level fraction unknown. Audit packet interpreter before further splits; attach state transforms where paired with actual writer/reader. Do not duplicate a whole arena transport per descriptor |
| `state`: Adam update, pack-only weight update/export, dense state ingress | `2ba062…`: core state body roughly 1.4 KiB before bias transport starts; kernel closures 3,264 B update, 2,336 pack, 768 ingress, disjoint in this variant | `adam:n` V/S/A/H, dense `dense_pack` / `dense_ingress` V/H | Dense ingress alone at most ~15–20%; pack-only is much larger and has update-adjacent use. Select cold dense ingress separately or attach to the consuming dense/optimizer stage; keep update+pack on a real fused path, gate pack-only recipes rather than removing the capability |
| `dw`: window/map, dY bias attachment | Successful recipes only; no matching ELF. `dw_engine.py` / `shared_engines.py` use dW and map calls with optional sums, not independent dbias outputs by design | Regular `dw:g…` V/S/A; map V/H | Keep shared dW contract; select map/window and bias only when needed if memory warrants. Bias fragment belongs here |
| `window`: conv, phase, dense, sum, combine, coef, copy, fold worker, sample stream, plus declared fragments | Successful recipes only; no matching ELF. Catalogue already selects engine and fragment sets (`engine_catalogue.py`, `shared_engines.py`, `window_stage.py`) | Conv/phase/BN chained FWD/BWD; dense and sample paths V/H; raw `g…` does not enumerate internal modes | No defensible per-mode fraction. Keep resource/selection boundaries; use TileEpilogue/prologue for same-chunk operations. Keep fold/stream workers only when requested; do not split ordinary dense math by forward vs transpose solely on direction |
| `halfword_copy`: NCHW/flat/raster copy, preserve/assemble/scatter/gather; optional leaky | `2babdc…`: ~2.7–3.2 KiB body around copy branches; 1,296 copy, 1,104 raster, 1,776 leaky closures (overlap). `copies/final/nchw-40` reference: body 3,184, entries 1,152 / 816 / 304 respectively; full standalone relink `6d0a14…` is 7,360 B | All four use NCHW `n_`; V/S/A use `r_`; no positive leaky/scatter/gather attribution from these keys | Ordinary NCHW/rows share the staging and copy kernel; exact path footprint unmeasured. Separate optional raster transforms by fragment where unneeded (leaky entry 304 exclusive of base/raster roots); first prefer producer/consumer compatible DMA or attach to window ingress; no proof the base NCHW path is 10% |
| `copy` (DMA) | 0 arithmetic kernel/body mode bytes by design; `291c0f…→f779f5…` adds DMA copy with 0 B max code delta | S rowcopy positively bound, other opaque keys | Keep; not a compute-engine split candidate |
| `max_pool_stripe`: FWD/affine FWD, BWD | `vgg1-relu/production` reference: body 2,240 B, init 320, FWD push 848 / affine 864, FWD compute 4,592 (+64 wrapper), BWD push 208 + compute 3,760, excluding helpers | V 40 dispatches, both directions (keys mode 2/1) | Both are substantial (direct entry groups ~5.5 KiB vs ~3.9 KiB before shared control); **keep** common stripe transport. Optional FWD/BWD linking only for recipes that truly exclude one; retain ReLU ingress fusion |
| `adaptive_sweep`: FWD/BWD | No linked request in the 45; sibling implementation shares counted window traversal (`adaptive_pool_sweep.py`) | V 4+4 mode 0/1 | Keep pending byte evidence; irregular adaptive windows still require an owner for traversal, cannot assume one affine DMA stream |
| `adaptive_pool`: other implementation | No matching linked request/dispatch here | — | No evidence for split; distinguish sweep and generic providers rather than inferring their use from `npu_adaptive` alone |

## Bias decision: implemented for ordinary dW, with a live transposed exception

`plan.md` §C.2 and the resolved 2026-11-21 decision, plus `C-engines.md` §3.2/§8, place **exact dY channel sums in the conv/Linear’s own dW**, not a sum of the previous producer’s output plus a combine pass. `shared_engines.py:121–130` wires the ordinary conv and map kernels for that attachment; `torch_xdna_device.cpp` attaches side results on eligible jobs. The gate still logs **12 `npu_column_bias` submissions, all in conv_autoencoder** (four each for 16×3×128×128 compact, 16×32×64×64 raster, 16×64×32×32 raster). The precise compact vs raster route is determined by `emit_bf16_column_sum` (`float_loss.py:758–770`): `column_bias_nchw.CompactNchw` describes frames consumed by `column_bias_ordered.emit_nchw_ordered`, and `column_bias_raster.emit_raster_bias` consumes raster dY. Both select **`float_loss`**; neither Python file is an independent linked engine. The ordered compact route uses FP32 partials and ordered combine/drain; raster shards channels and maintains row order, with scratch for narrow tails. `63661b…` has direct replay evidence for compact and raster keys. Dense H1's dbias pass and V/S absence of these executor keys do not establish exact coverage of every bias in those models.

This is a residual conflict with the target, not evidence the ordinary attachment is missing. The current `TransposedPhases` path (`torch_xdna_device.cpp:11195–11197` and `column_bias_execution.inc` opening comment) reverses X and dY for dW: the ordinary bias tap on the *second* operand would sum X. Retain the fallback until a fragment can sum original dY at its actual dW ingress (phase-aware ownership, no repeated counts across passes/taps and correct crop/padding). Verify the original FP32 accumulation/ordered combine and BF16 publication before replacing it. A producer epilogue is not a drop-in fix. Forward `parameter_pack:bias_v…` is unrelated to dbias.

## Priority and union-fit predictions

1. **Remove the transport bundle from Adam widen and dW publication.** A3 owns widening; do not implement a second cast path in parallel. Use a separately linked BF16 row operation only where a standalone consumer remains. A widen-only `2ba062…` would drop 5,296 B of exclusive kernels/helpers even without control shrink: modelled code end ≤14,224 B if layout/widen replacement does not grow and other cores do not become limiting. A widen-only `9f6c21…` drops 4,640 B, modelled ≤13,232 B under the same conditions. Confirm intended mode routing for both before counting these as avoided partitions; H’s widen is tied to the surviving `a36fd1…` image, not a successful union. Attach dW compact to the accumulator’s publish path only if downstream layout/order can be produced there.
2. **Make the surviving column bias path a selectable provider, then attach original dY inside transposed dW.** This stops paying for add/mask/widen/compact on bias jobs and avoids a whole submission when the transposed attachment is proven. `7e8619…` is only 496 B over; deleting unneeded compact alone accounts for ~1,104 B (480 exclusive + ~624 body) before relayout, or removing truly unneeded legacy frame accounts for ~5.2 KiB. If both frame and transport are needed, selecting providers rather than removing an actively used stage is the fix. The old baseline for that request fit, but is not a before/after test of this proposal.
3. **Make mixed `float_reduce` emit map or reduce control only when requested and link the corresponding arithmetic.** Keep casts and activation backward next to the existing producer/consumer (`TileEpilogue`, input prologue) when exact and all uses permit. Under 013/025 and 042, segment by data path and composition, not by the latest model's opcode. `1197bd…` map-only candidate: reduce-exclusive 2,848 B before control shrink, enough against 2,192 B overflow if reduce is not in the union. Conversely map-exclusive is 2,688 B, but do not count that if cast still needs it and has not been replaced. `39d8d8…` and `db04b8…` can benefit from a separate cast-only path only if the union no longer needs general map/reduce; never credit removal of the full cast/map family if a cast consumer remains. `2babdc…`: map-exclusive 1,888 B or reduce-exclusive 2,688 B against 1,328 B overflow, provided that family is not used. Individual cast-only dispatches in a union that truly uses both families do not justify dropping either without an attachment or a smaller lowering.
4. **Split the bias-packet variant out of `parameter_pack` and narrow state/copy variants.** The bias-only branch in `db04b8…` can lose ~3.7 KiB flat-exclusive kernel code if there are no flat users; a flat-only recipe saves ~0.7 KiB kernel code plus the bias branch, not enough by itself for that union. Treat halfword transforms and dense cold ingress as opt-in; do not split a transport that truly services both adjacent stages without measuring added traffic and switches.

| Rejected request | Code end / bytes to recover | Conditional path to fit (not a verified avoided split) |
|---|---:|---|
| `7e8619e72e6795fe` | 16,880 / 496 | Specialize `float_loss`; omit compact or frame only if absent from the desired stream |
| `9f6c21436e51bbcb` | 17,872 / 1,488 | Widen-only transport specialization or attachment; confirm intended bias/transport modes before counting |
| `2ba062bcee5baabd` | 19,520 / 3,136 | Adam ingress replaces a widen-only transport dependency |
| `1197bdf97e52c17d` | 18,576 / 2,192 | Map/reduce admission and cast/activation attachments, if one family can be excluded |
| `2babdc3209cea28a` | 17,712 / 1,328 | Reduce vs map selection; narrow halfword modes if needed; data headroom must also be measured |
| `39d8d8fb4155bd43` | 18,848 / 2,464 | Same reduce specialization; mean + elementwise use must be preserved; measure net savings (not demonstrated by a cast-only change) |
| `db04b87e39b5e6fa` | 18,592 / 2,208 | Row specialization or bias-only pack if eligible; flat-only pack saving by itself insufficient |

The conflict receipts isolate the three transport rejects to just core `(0,2)`; the next-largest cores are 11,488 B (`7e8619…`), 12,368 B (`9f6c21…`) and 14,160 B (`2ba062…`). The four float-reduce rejects overflow on all 32 cores. Thus, for transport, retiring singleton paths directly addresses the measured limiting core; it is not enough to shrink a non-limiting worker.

Cross-checks against whole-image `code_max`: `a36fd1…→7e8619…` adds frame to copy+transport: **+5,312 B**; `a36fd1…→9f6c21…` adds parameter pack: **+6,304 B**; `f338fd…→1197bd…` adds elementwise: **+5,120 B**; `ce7694…→39d8d8…` also adds elementwise: **+5,120 B**; `c1f3e7…→2babdc…` adds float reduce [float]: **+7,952 B**. These deltas include layout, shared helper reuse and possible worst-core changes; do not add them as independent per-mode savings.

Open checks: recover the original per-stage selected-image map and intended stage list for rejected unions before declaring any avoidable partition; relink after A3 with retained successful `.prj` artifacts and per-core size receipts; compare exact dY and bias values against current ordered routes on tconv and grouped/phase geometries; preserve any separately observed source formats when attaching casts/masks; verify stack, data, and steady-state submission/time costs. Do not count a code-only fit as a partition win until those checks pass.

## Image inventory (45 requests)

Full request IDs below. `Text` is max `code_end`; † is rejected (reported required code). `Observed` is a positive, conservatively bound subset of model keys, not a complete trace; unlabeled window stages are shown as `window` rather than inferring their inner selector from the raw key. The engine/mode tables above cover zoo observations not uniquely bound here.

| Request | Text (B) | Linked engines and fragments | Observed |
|---|---:|---|---|
| `001d662dc38a4036` | 16224 | parameter_pack, float_reduce[cast], float_elementwise | A parameter_pack:rowcopy |
| `00bcec25bb9df653` | 12736 | window(conv+combine+copy)[prologue], float_reduce[relu] | — |
| `0a1511b3471ab8e8` | 14320 | window(copy), state, parameter_pack | H adam:n, parameter_pack:row_gradient_b; V adam:dense_pack_k, adam:n, parameter_pack:c |
| `10cba6976eb69b60` | 14768 | window(conv+coef+phase)[stats], copy | S window |
| `1197bdf97e52c17d` | 18576 † | float_reduce[float+relu+cast], float_elementwise | — |
| `20440a08c7ddbea2` | 14496 | window(dense+sample_stream), float_ce_log[rows] | V window |
| `25f6e087978175c5` | 13504 | window(conv+coef)[epilogue], copy | S window |
| `291c0f2e5b55a238` | 13168 | window(copy), dw, parameter_pack | S dw:g, parameter_pack:field_gradient_v |
| `2ba062bcee5baabd` | 19520 † | state, float_loss[transport] | — |
| `2babdc3209cea28a` | 17712 † | halfword_copy, float_mean, float_reduce[float] | — |
| `39d8d8fb4155bd43` | 18848 † | float_mean, float_reduce[float+cast], float_elementwise | — |
| `4117278d199583df` | 16256 | float_reduce[float], float_elementwise | A float_reduce:m7 |
| `43b230421bc998e8` | 13472 | window(copy), float_reduce[float+relu+cast] | A float_reduce:cast, float_reduce:m2, window |
| `49afd4e126b0e479` | 16176 | window(conv+sum+combine+coef+copy)[prologue+stats], copy | S copy:rowcopy, window |
| `4d7f4c11b50e291f` | 16112 | parameter_pack, float_mean, float_elementwise | S float_mean:mean, parameter_pack:rowcopy |
| `4f4dc6f094c91fe8` | 14608 | window(conv+phase)[prologue+epilogue], copy | — |
| `615b779790623007` | 13168 | dw, parameter_pack | V dw:g, dw:map, parameter_pack:field_gradient_v |
| `63661bd6b6ada60d` | 14256 | window(conv), copy, float_loss[transport] | A float_loss:bias; V window |
| `6d0a142b2a44c774` | 7360 | halfword_copy | V halfword_copy:n |
| `7d710a07c8355cb0` | 16048 | copy, max_pool_stripe | V max_pool_stripe |
| `7e8619e72e6795fe` | 16880 † | copy, float_loss[frame+transport] | — |
| `885c1f96c5402f93` | 10816 | window(dense+fold_worker+sample_stream+combine)[prologue] | V window |
| `890c7da3ab570d87` | 13552 | window(conv+fold_worker+sample_stream)[prologue+epilogue] | V window |
| `97d8d80c0b441376` | 14768 | window(dense+fold_worker+sample_stream), state, float_reduce[cast] | H adam:dense_ingress_k, adam:dense_pack_k, window; V adam:dense_ingress_k, adam:dense_pack_k, window |
| `998c306fb5f7bb89` | 14560 | state, copy, float_loss[frame] | S copy:rowcopy |
| `9f6c21436e51bbcb` | 17872 † | parameter_pack, copy, float_loss[transport] | — |
| `a12bae7a11f3d198` | 14640 | parameter_pack, float_elementwise | V parameter_pack:rowcopy |
| `a36fd10b889c0ded` | 11568 | copy, float_loss[transport] | H float_loss:widen |
| `a9024245a60ace31` | 13792 | window(conv+phase), parameter_pack | A parameter_pack:bias_v, window |
| `ac1344137efa30eb` | 15520 | copy, float_loss[frame], float_reduce[cast], float_bn | S copy:rowcopy, float_bn:tracked, float_loss:n |
| `b037735363407513` | 14272 | state, parameter_pack, copy | A adam:n, parameter_pack:c, parameter_pack:row_gradient_b; S adam:n, parameter_pack:c, parameter_pack:field_v, parameter_pack:row_gradient_b |
| `b67837c4e8bcf9b4` | 15296 | window(conv+combine+copy)[prologue], parameter_pack | A parameter_pack:bias_v, window; S parameter_pack:bias_v, window; V parameter_pack:bias_v, window |
| `c1f3e7f6f1ba28b7` | 9760 | halfword_copy, float_mean | H halfword_copy:n; S halfword_copy:r |
| `c8bebbb949d1248c` | 15440 | window(conv+copy)[prologue+stats], dw, copy | A dw:g; H dw:map |
| `cce5951e08e367bd` | 12816 | parameter_pack, copy, float_loss[frame] | S copy:rowcopy, parameter_pack:c |
| `ce7694a235376639` | 13728 | float_mean, float_reduce[float+cast] | S float_reduce:cast, float_reduce:m11, float_reduce:m12, float_reduce:m13, float_reduce:m15 |
| `db04b87e39b5e6fa` | 18592 † | parameter_pack, float_reduce[float+cast] | — |
| `dbeedd70b2016cf7` | 15920 | window(phase), copy, float_loss[transport] | — |
| `e096f0027b6b3ccb` | 15216 | window(conv+copy)[prologue+sigmoid_backward], float_reduce[cast] | A float_reduce:cast, window |
| `e0ac97d11abe34f7` | 11456 | window(conv+copy)[prologue+epilogue], copy | A window; S window |
| `e1ca95244de6ee23` | 12640 | window(conv+sum)[prologue+epilogue], copy | S window |
| `f00306ee2db64117` | 16224 | window(fold_worker+sample_stream+combine)[prologue], state | V adam:dense_ingress_k, adam:dense_pack_k, window |
| `f338fdedb91b4ba8` | 13456 | float_reduce[float+relu+cast] | — |
| `f779f51baa5778be` | 13168 | window(copy), dw, parameter_pack, copy | — |
| `f7b4c356564b5e91` | 15296 | window(conv+combine)[prologue], parameter_pack, copy | — |

## 2026-11-27 implementation checkpoint: fragment admission

`float_loss` now admits `frame`, `add`, `threshold`, `bias`, and `compact` separately. The native catalogue does not admit Adam widen; the raw legacy A/B fixtures explicitly request `legacy_widen`. `float_reduce` emits map control and streaming-reduction control only when requested; BF16 ordinary and blocked maps have their own selectors so neither unnecessarily pulls in the corresponding reduction. Pointwise opcodes remain data-selected. `parameter_pack` admits `bias` and `pack` separately. The old non-`all` bias fixture still uses the flat pack path. No attachment, tensor layout, numerical kernel loop, or DMA emitter was changed by this admission work.

Focused pinned links, design `fefc62a984bc9fba`, from A3 `e103d6e543f62abf`. The first and last columns measure different things: max code end includes alignment and all generated code; kernel/helper size sums unique `T/t/W` symbol addresses on `(0,2)` excluding `core_0_2`, `__start`, and `_main_init`. The four successful A3 images did not retain ELFs, so their pre-change symbol sizes are unavailable from their receipts.

| A3 request → new request | Fragment selection | Max code end before → after (B) | `core_0_2` before → after (B) | Kernel/helper before → after (B) |
|---|---|---:|---:|---:|
| `63661bd6b6ada60d` → `f60878d6cfb9da6f` | Bias | 14,256 → 11,232 | — → 5,616 | — → 5,472 |
| `e096f0027b6b3ccb` → unchanged | Cast | 15,216 → 15,216 | — → 4,432 | — → 10,640 |
| `ce7694a235376639` → `c3fa90fd4a505daa` | FP32 reduce, map, cast | 13,728 → 13,728 | — → 3,760 | — → 9,824 |
| `b67837c4e8bcf9b4` → `51c01a27d86eb68e` | Bias packet | 15,296 → 10,624 | — → 3,168 | — → 7,312 |

Receipts and retained `.prj` trees: `~/.cache/torch-xdna2/gates/engine-split.kOn6e5/`. These four were already fitting; their links do not establish a recovered oversize union. `TransposedPhases` still uses standalone ordered original-dY publication. Its swapped left operand is tapped repeatedly in dW, whereas the bias route owns original logical raster rows or ordered NCHW frames. No equivalence between those orders is claimed. Standalone dW compact, threshold, casts, and forward bias packet remain available at their original boundaries.

### A3 inventory replay and hardware, 2026-11-27

Replayed all 60 A3 inventory request IDs from `a3-accept.8S3DiL/image-audit.tsv`: **49 linked, 11 capacity conflicts, no unclassified failures**. Mappings for 27 requests preserve all eligible old fragment capabilities because exact selected-mode provenance was unavailable; those are conservative probes, not claims about what a narrower runtime recipe could do. No historical oversized union fit in this replay. Eight conflicts had unchanged limits. The three that shrank still overflowed:

| A3 request | Max code end before → after (B) | `core_0_2` before → after (B) | Kernel/helpers before → after (B) |
|---|---:|---:|---:|
| `2ba062bcee5baabd` | 19,520 → 19,120 | 7,584 → 7,312 | 11,792 → 11,664 |
| `7e8619e72e6795fe` | 16,880 → 16,512 | 6,320 → 6,080 | 10,416 → 10,288 |
| `9f6c21436e51bbcb` | 17,872 → 17,344 | 7,104 → 6,704 | 10,624 → 10,496 |

A further selected bias-packet image (`a9024245a60ace31` → `39f8f2b51d833d8e`) went 13,792 → 9,136 B max code, with new body/kernel-helper sizes 2,832/6,160 B. All per-request sizes and conflict receipts are in the gate's `image-audit.tsv` and `image-symbol-sizes.tsv`; `-` indicates a missing retained ELF, not zero bytes.

Locked VGG, StyleNet, AE and dense H1 all passed their model checks with no amdxdna journal delta, no per-op fallback count increases and no host-run chains. AE retained all 12 standalone column-bias dispatches over the four-step gate. The comparison in `dispatch-comparison.tsv` is single-run and does not support a speed claim. No two-size isolated exact hardware parity was run for the operations proposed for attachment, and no such attachment is accepted here.

### Follow-up replay, 2026-11-27

Design `1b2a54ce5edcb2b0` shares full/tail controller loops for binary BF16 and standalone compact. The full 60-request replay produced **50 links, 10 capacity conflicts** with the same mapping policy. `7e8619…` now fits the complete post-widen capability set (max code/data 15,808/13,056 B; `core_0_2` 5,376 B and kernel/helpers 10,288 B). Its controller reduction is 704 B compared with the previous replay. This is a static fit, not a measured avoided model submission.

| A3 request still conflicting in full replay | Current limit | What would have to change |
|---|---:|---|
| `2ba062bc…` | 18,432 B code | The state-only replacement links at 8,272 B, but only represents schedules where the A3 optimizer retired the sole transport user. |
| `9f6c2143…` | 16,656 B code | Generic pack + all residual row modes links at 15,296 B; generic pack without transport links at 5,840 B. Full replay also includes the bias packet because its stage provenance is absent. |
| `1197bdf9…` | 18,576 B code | Conservative recipe needs both FP32 families alongside activation, cast and elementwise. A narrower candidate requires evidence that the removed family is not used. |
| `2babdc32…` | 17,712 B code | Both FP32 control paths plus mean and halfword copy are present. A map-only or reduction-only boundary needs original recipe provenance. |
| `39d8d8fb…` | 18,848 B code | Mean and elementwise remain alongside both FP32 paths and cast. One-path admission or a real attachment is needed. |
| `db04b87e…` | 18,592 B code | Conservative variant includes both pack modes and both FP32 paths plus cast. Bias-only is not equivalent to generic pack. |
| `09574696…` | 16,752 B code | State + dense Adam; neither controller changed here. |
| `577cdc13…` | 16,704 B code | Window/prologue + dense Adam; neither controller changed here. |
| `af24b693…` | ≥66,432 B core data | Window + dW + state + dense Adam + parameter pack; code-only shrink cannot repair the data overflow. |
| `b2e19a86…` | 22,144 B code | Window + dense Adam + both parameter pack fragments; not a float-loss controller bottleneck. |

Receipts: `~/.cache/torch-xdna2/gates/engine-follow.BU7JUB/`. The full replay and focused `7e8619…` build completed.

### Ordered original-dY ingress in transposed dW, 2026-11-27

Native schedules now require the ordered bias fragment on the deferred transposed dW image. The original dY is bound before its producing event releases the read; the job retains the compact allocation and version or the immutable raster owner. The ordered numerical stream precedes the corresponding dW passes in the same submission, not once per tap/pass. The bias stream fences and retires its resources before dW configures the same shim/memtile channels. This is sequential channel/lock reuse, not an assertion of spare channels for concurrent DMA. Existing resident banks and named queue/descriptor/geometry bounds, frame sums and ascending ordinal combine are unchanged. The raw-drain reissue path does not replay the already-fenced ordered stream.

| Selected image, matched without/with bias | Max code (B) | Max core data (B) | `core_0_2` (B) | Kernel/helper bytes |
|---|---:|---:|---:|---:|
| `3b8c6cf5d25ae7b0` without bias | 6,496 | 60,864 | 4,016 | 2,336 |
| `5a4c90ea195a3991` with bias | 14,624 | 61,120 | 8,000 | 6,480 |

The selected image has at least 1,760 B code and 4,416 B data headroom across all 32 cores. A focused `dw + bias` image linked at 14,624/52,864 B. Locked raw `dw + bias` cancellation checks returned BF16 `1` exactly in compact `16×3×128×128` and both raster sizes (`16×32×64×64`, `16×64×32×32`), with no journal delta. These dispatches verify the bias stream on a co-resident image; the integrated AE gate separately verifies launch grouping and bounded gradients, not standalone-versus-attached full-model bitwise parity. Receipts: `~/.cache/torch-xdna2/gates/tconv-bias.RRobXL/`.

### Unused convolution dW compact retirement, 2026-11-27

Removed the unused `float_loss:dwcompact` ABI, emitter and core entry point. No native caller was present; convolution Adam still reads FP32 G. The dense projection compactor and its word-ownership tests remain. The retired standalone emitter's test exercised only that emitter and was removed with it. The catalogue rejects the retired mode explicitly.

| Historical A3 recipe | Previous maximum code | Current maximum code | Previous → current `core_0_2` | Previous → current kernel/helpers |
|---|---:|---:|---:|---:|
| `7e8619e72e6795fe` | 15,808 | 14,928 | 5,376 → 4,976 | 10,288 → 9,808 |
| `9f6c21436e51bbcb` | 16,656 | 15,792 | 6,016 → 5,632 | 10,496 → 10,016 |
| `2ba062bcee5baabd` | 18,432 | 17,568 | 6,624 → 6,240 | 11,664 → 11,184 |

The conservative manifest replay now links **51/60** with nine registered conflicts: `9f6c2143…` newly fits, `2ba062bc…` remains 1,184 B over with all residual row modes and all other previous conflicts are unchanged. This measures static fit, not a newly avoided production switch. Receipts (including all sizes and mappings): `~/.cache/torch-xdna2/gates/compact-retire.v4wlAG/`.
