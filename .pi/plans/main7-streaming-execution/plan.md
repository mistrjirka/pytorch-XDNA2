# MAIN7: streaming execution on XDNA2

## START HERE

**Handoff: 2026-12-01 evening.** Read this section, then the [xdna-training-goals skill](../../../.agents/skills/xdna-training-goals/SKILL.md), then the status, priority order and next steps below. Performance work was paused by the user.

**Goal:** train any PyTorch network fully on the XDNA2 NPU, with strict numerics and a steady step faster than CPU BF16. Twelve fixtures pass strict numerics; the five zoo models are still slower than CPU BF16. The known step-1 affine host packs are open, not part of the design.

**Resume at ResNet18 binding replay.** It patches changed input BO addresses instead of re-uploading instructions. The patch and `HANDOFF.md` are in `gates/resnet-binding-replay/`; five of six host tests passed, with no NPU run on the patch. Report the image-composition design to the user before building it.

**Locations:** working tree `~/programovani/xdna/torch/wt/packed-layout` (`feat/packed-layout`); Git store `~/programovani/xdna/torch/repo`; durable evidence `~/programovani/xdna/torch/evidence/gates/` (abbreviated `gates/` below). Zoo CPU references are in `gates/zoo-references/`, except VGG’s revised-learning-rate set in `gates/vgg-zoo-lr.QS83d9/refs`; see [zoo-reference-config.json](zoo-reference-config.json). `~/.cache/torch-xdna2` is scratch. The workspace map is `~/programovani/xdna/README.md`; old `~/programy/...` paths are compatibility symlinks only. Python with torch: `/home/jirka/programovani/magistr/nis/.venv/bin/python`.

Use [plan history](history/README.md) and the [November agent-context archive](../../../docs/history/agent-context-2026-11/README.md) for old evidence, not current instructions. Design intent is in [NPU Execution Architecture](../../../docs/design/npudesign/NPU_Execution_Architecture_v3.md).

## Intent and principles

> “intended to be faster and more efficient than CPU, with ideally every operation on NPU and not being stalled by host transitions and data preparations.”
>
> — User, 2026-11-21

- **Optimize minimum end-to-end time.** The streaming redesign addressed host work between engines, which had consumed about two thirds of the step. The host plans, patches addresses and dispatches; kernels and DMA loop over data on the NPU. Process each chunk through its prologue → engine → epilogue without an intervening host pack or unpack. Multiple engines can run as a chain in one launch.
- **General engines, not the sandbox.** Zoo and lab models are verification cases, not the target. No model or op whitelists, network-specific tuning, shape-specific shortcuts or trimming capabilities to make an image fit. Verify legal shapes outside the zoo too (odd dimensions, non-power-of-two channels and larger batches). Missing support is unfinished work and fails by name.
- **One catalogue.** Export it at build time and load it in the planner: an op maps to engines, fragments and layouts. A new op or loss is a catalogue entry, not planner code. Configure reusable engines with data (tap tables, modes and shapes), not handwritten schedules per model.
- **One schedule for forward, dX, dW and optimizer.** Batch dW after the last dX. Split only for a verified resource conflict (Case A) or a measured data-path benefit (Case B). State the reason for every boundary; distinguish launches from image switches.
- **A program is code plus static hardware configuration**, not a forward, backward, dW or optimizer pipeline. Do not turn an attached fragment into a separate full-tensor pass without a real dependency or resource reason.
- **Producers write consumers’ layouts.** Optimizer state stays on the NPU, and the update writes the layouts its readers need without a separate widen or repack pass. Lazy host views are for host-only reads, such as checkpoint inspection, not tensor handoffs between engines.
- **Temporary compatibility scaffolding is not design.** Do not add environment variables as substitutes for defaults.

**Dense design:** reuse the window-matmul engine for Linear as the approved 1×1 convolution; use the transposed weights for dX, attach bias sums to dW where the ordering permits, and split on verified overflow. General K requires FP32 accumulation across blocks. Check flatten order, leading dimensions, autograd and version counters, int64 bounds, and bias in the accumulator before a single rounding.

> “I agree with the dense engine do it” — User, 2026-10-30

## Rules

### Execution and acceptance

- Non-scalar ops run on the NPU or fail by name. No CPU fallback. Adam and other optimizer updates run on the NPU. The host may keep Adam step counters as CPU scalars, directly update BatchNorm `num_batches_tracked`, and perform scalar `.item()` reads (`.item()` can first trigger queued NPU work).
- Fail explicitly for unbound or unsupported paths; use counters to verify the selected route. Prove in-order queue execution before relying on it.
- Preserve strict loss and gradient checks, using `tests/npu_tolerance.py`; read gradients before optimizer updates. A passing exit code or strict numerics alone is not acceptance. Every zoo model’s steady step must beat CPU BF16 under comparable conditions, without host transitions or data preparation dominating it.
- Use all 32 cores for independent work (4 rows × 8 columns); 8 row-0 workers are not enough. Document exceptions for work that is tiny by construction or ordered by the numerical contract. Use `aie::` vectors for lane work. No noinline calls, software float or integer `/` or `%` inside per-element loops. Report workers and ns/element at two sizes against the measured DMA ceiling.

### DMA and code size

- Use fixed setup plus a resident template and replay for same-geometry work. Wave count may grow only at a named hardware bound, not per tensor tile. A refill is minimal (address patch + queue push, with required fences). Document each bounded loop in a one-line comment: constant or `ceil(size / named bound)`.
- For four-row pool/copy transport, keep rows in lockstep, account for tail phases and use at least two ingress slots; one resident template per column. Respect actual shim and memtile limits.
- **The check is done by reading the code (static audit of every DMA-emitting loop and fan-out); an item counts as fixed only once a measurement agrees.** Both are required; neither alone is sufficient. Include native fan-out and emitters added after the earlier audit, even those previously marked fixed.
- Each `KernelSpec` declares its flags: `-Oz` for scalar, exact-arithmetic and control kernels; `-O2` for vector loops only where measured faster. Keep one flag set per translation unit, share compact exact-float helpers and link only the handlers needed by the graph. For a single-engine overflow, report per-symbol sizes and compare `-Oz` and `-O2`; split oversized groups on verified bounds, not by dropping ops.
- AIE2P has 16 KB code and 64 KB data per core; 512 KB per memory tile. Check linked code and data on **all 32 cores**. Static footprint fractions are not measured savings; do not add independent per-mode savings estimates.

> “this is not something you do empirically, it's something you do by reading the code” — User, 2026-11-22, on the DMA audit. The 2026-12-01 clarification requires measurement too.

### Evidence gates

- Distinguish written changes, successful builds, host tests, focused hardware results and strict whole-zoo results.
- A host-only emit at two sizes can confirm the instruction count; it cannot establish a hardware timing win.
- Use the gate supervisor, one NPU process, fixed physical cores and explicit memory/time limits. Retain the raw data needed for follow-up analysis instead of rerunning the same build.
- Compare CPU BF16 under the same harness and power profile. Separate steady timing arms from warm-up and correctness probes.

### What every zoo receipt reports

> “it's important to fix the issue where the list must not grow with the data size … this is horrible, the performance is bad; record the exact indicators we are trying to fix.” — User, 2026-12-01

1. Words per launch at two sizes for each changed emitter. Words must not grow with tensor size except for the hardware-minimum refill at a named bound.
2. Words per steady step, largest launch and launches over 20k words, with a named hardware reason for each. The old 100k-per-step estimate is not an acceptance threshold.
3. Launches, distinct images and switches per steady step; record each boundary’s reason (resource capacity, image change, sync or flush). No unexplained boundaries.
4. Wall vs CPU BF16, NPU busy vs ideal math/physical floor, and NPU idle and measured host CPU time. Do not equate elapsed idle time with CPU time. Rank work by measured excess over max(bytes / 32 GB/s, useful MACs / active-core peak); compare with a matched stub when isolating compute.
5. Steady F/D weight repacks (`parameter_pack`) per step, target zero. Moving a host pack to a new device pass each step does not close it.

## Current status (2026-12-01)

**Coverage:** twelve fixtures (five zoo plus K4, depthwise, grouped, dilated and stride-2) pass strict numerics with zero non-scalar CPU ops in the existing counters. Many CPU-compute overrides are not counted, so these results do not prove zero non-scalar CPU computation. The known exception to resident data movement is eight StyleNet/U-Net affine dW host packs on step 1. This is coverage evidence for those fixtures, not a claim that every override has been closed.

**Speed:** last full five-zoo ABBA, `f510100`, vs fresh CPU BF16 baselines under the performance profile. None beats CPU. The handoff calls the overall gap 2–11×; the rounded pairs in this table imply about 1.8–8.6×.

| Model | NPU steady step (ms) | CPU BF16 (ms) | Instruction words/step | Steady F/D repacks |
|---|---:|---:|---:|---:|
| AE | 270 | 36 | 2.19M | 0 |
| ResNet18 | 591 | 69 | 9.28M | 3 |
| U-Net | 542 | 103 | 8.47M | 8 |
| StyleNet | 528 | 291 | 7.44M | 2 |
| VGG11 | 954 | 342 | 3.44M | 1 |

Sources: `gates/zoo-cache-fix-f510100/receipt.md` and `gates/step-profile-20261201/follow-up-real-profile.md`. AE reached about **202 ms** in a subsequent focused run (`ada6a95` + `7c282fb`, sigmoid backward 76 → 6.3 ms); not yet zoo-gated.

### Measured causes and indicators

- Useful matrix math at peak accounts for only 0.3–3.7 ms per step. Software float, padding/lane waste and Adam transport leave launches far above their physical floors (`gates/step7-physical-floors/excess-by-model.md`).
- About **9 ns per instruction word** in the register-only probe. An 82% cut on sigmoid backward saved only 2.7 ms; word count is not the main time sink. Rebuilt BD and RTP transactions are a symptom. The historical cross-launch fit was confounded. Word growth was measured in V10 bias (3,798 → 4,197 at 4× channels), grouped spatial, and the earlier AE sigmoid-backward route.
- Host time was 48–295 ms per step. ResNet18’s 142.6 ms host gap included 70.8 ms binding (44.7 ms context acquisition); 65/110 replay misses were from binding changes. VGG `npu_dense_linear.prepare` alone took 116 ms.
- ResNet18 step 7: **110 launches** (103 logical submissions and 7 size splits), **24 images, 80 switches**. The device supports 16 contexts per process; the cache cap of 15 against 24 images leads to context churn every step. Every core links every engine in its capability union; window forward/backward unions of 16.8/21.1 KB exceed the per-core code limit. See `gates/structure-diagnosis-20261201/report.md` and `gates/context-churn-20261201/`.
- Zoo image switches span 12–80 per step, about 2 ms each. Attribute time before combining estimates; switches, words and excess device work are not additive proxies.

### Completed work and boundaries

- **Program-cache identity:** `a578720`; a second process on the same build compiles zero programs.
- **Gate harness:** freezes the sources and harness, warms up untimed, rejects compilation in timed arms and runs strict coverage fixtures once per build.
- **Resident F/D writes:** admitted for K1/K4 cases only; K3/K7 need a memtile transform.
- **Bias gradients:** ordinary conv/Linear dW attaches bias sums; transposed dW uses ordered original-dY ingress.
- **Spatial K4:** the guarded whole-raster route covers forward, dX, dW and original-dY bias. This does not imply fused F/D writes for its flat Adam route.

### Where to look next

| Evidence | What it answers |
|---|---|
| `gates/resnet-binding-replay/HANDOFF.md` | Remaining host-test failure and the WIP patch |
| `gates/step7-physical-floors/excess-by-model.md` | Which launches have the largest measured excess |
| `gates/structure-diagnosis-20261201/report.md` | Image composition, binding and context churn |
| `gates/fast-exact-dw.3t70J1/option-f.md` | Why dW should reuse the transformed forward X |

**Open execution paths:** the convolution overrides in `torch_xdna_device.cpp` still contain a CPU path. Remove the conv CPU path; unsupported shapes fail by name. See the CPU-computation removal work below.

## Priority order (user, 2026-12-01)

1. Launches over their physical floor.
2. Host waits.
3. ResNet18 structure (fit a step in ≤16 contexts with zero reloads).
4. Instruction streams as a symptom of the design: per-tile unrolled transactions instead of resident data movement.
5. Program switches.

> “why are they even there; they might be a symptom of a wrong approach somewhere.” — User, 2026-12-01, on instruction streams

## Decisions

### Approved work and sequencing

- **Standing approval (user, 2026-11-27):** “I approve anything that goes with the spirit of the plan of reducing the time while not violating the antipatterns checks.” Ask first about new P/F/D state layouts or numerical-contract/tolerance changes. Writing existing consumer layouts directly is approved.
- **Option F approved, not started.** Forward conv publishes the transformed X it actually used, and dW consumes it. Removes the eight step-1 packs; same tolerances, strict zoo required. See `gates/fast-exact-dw.3t70J1/option-f.md`.
  > “yes, otherwise we violate the rules” — User, 2026-12-01
- **Conv3d after performance work; not started.** Extend the existing spatial engine with a depth dimension. Use whichever arithmetic is faster; expect BFP16 as in 2D and confirm with a measured two-size ns/MAC comparison. ConvNeXt is deferred.
  > “it should probably be what is faster, otherwise it doesn't make any sense” — User, 2026-12-01

### Numerical contracts

- **Depthwise contract (user, 2026-12-01):** independent BF16 operands and deterministic accfloat/FP32 partials, with no intermediate BF16 conversion and one final BF16 RNE. AIE2P accfloat is not IEEE FP32 RNE at every addition. No software exact-add correction or tolerance exception.
- **VGG option 1 (user, 2026-11-30):** keep block-float numerics; use the VGG learning rate selected by the predeclared CPU-reference stability criterion, not by the NPU outcome. Strict tolerances and other fixtures stay unchanged.
- **K3 SGD option A (user, 2026-11-29):** keep BFP16 forward. The known fixture miss comes from near-zero ReLU mask changes; keep it documented as an expected precision exception without changing layout or tolerance. Revisit only if a real network shows training drift.

## Open items and next steps

### CPU-computation removal (planned, not started)

**Remove all CPU computation paths (user, 2026-12-01).** The scalar bookkeeping exceptions in Rules still apply.

1. Census every CPU-compute site. Many `ScopedMappedCpu` overrides are not counted by the current fallback census, so “zero non-scalar CPU” is unproven.
2. Delete unused paths, the conv CPU path, `XDNA_NPU_MODE` 0/1 and the leftover knobs `XDNA_ZERO_COPY_FALLBACK` / `XDNA_PROFILE_FALLBACK`. Unsupported ops fail by name.
3. Build NPU engines for ops real networks need, ranked by the census.

### Performance queue

Work in priority order above. Use the existing measurements before authorizing a new run.

1. Finish binding replay using the saved handoff.
2. Fit every model in ≤16 contexts with zero steady reloads. **Report the image-composition design to the user before building it** (per-core engine placement or composition by phase). Explain splits using actual resource evidence.
3. Attribute and reduce VGG `npu_dense_linear.prepare` (116 ms host). Use the physical-floor diagnostics to rank launch work rather than optimizing words in isolation.
4. Remove remaining steady F/D repacks via memtile. Separately implement option F for the step-1 packs, and close the named convolution coverage/debug-path items above.
5. Re-audit every launch over 20k words, including emitters added after 2026-11-27. Use compute stubs, words-only replay, empty launch/switch timing, host attribution and opcode breakdown to explain regressions. Confirm at two sizes.
6. Then run one strict five-zoo gate with frozen ABBA against `f510100` and report all five indicators. Use untimed warm-up, the performance profile and fixed physical cores; follow the skill’s serial and capture rules. Do not infer a full-gate win from a focused run.
