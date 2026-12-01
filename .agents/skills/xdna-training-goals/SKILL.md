---
name: xdna-training-goals
description: Use when planning, prioritizing, judging or reporting torch-xdna2-packed NPU training work, especially when deciding whether a change fits the plan, whether a fix is general, or what "done" means for a model.
---

# torch-xdna2-packed: goal and core values

Start at the [current plan’s START HERE](../../../.pi/plans/main7-streaming-execution/plan.md#start-here). This skill records the working rules and shortcut checks. The [November archive](../../../docs/history/agent-context-2026-11/README.md) is not current guidance.

## Goal

A general, reusable PyTorch training backend for the AMD XDNA2 NPU. For **any** network, a steady training step must run on the NPU and be faster than the CPU BF16 baseline, without host packing, crossings or emulated engines. Zoo models (StyleNet, VGG, ResNet, U-Net, autoencoder) are verification cases, not the scope. A fix that only helps one model's shapes is incomplete. Each change should name the class of networks it fixes.

## Core values

- **NPU-owned data movement.** The host plans, patches addresses and dispatches. It must not pack, unroll or feed tensor data. Same-geometry work is one resident template plus replay. Actions, submissions and instruction bytes must not grow with tensor size. Unrolling repeated streams has always measured worse; do not reintroduce it, even across launches.
- **No CPU fallback.** Non-scalar ops run on the NPU or fail by name. Missing support is unfinished work, including emulation through another engine plus repacks. Unbound ports fail explicitly; no silent scratch binding. The host may maintain Adam step scalars, directly update BatchNorm `num_batches_tracked`, and perform `.item()` reads.
- **Use the whole array: all 32 cores (4 rows × 8 columns).** An engine whose independent work items (sheets, rows, slabs, chunks) run on fewer cores than the array has is unfinished, even when numerics are exact. One core per column (8 of 32, row 0 only) is the same shortcut, not a fix; rows 1–3 are fed through memtile row packets (`broadcast_split_dataflow` PACKET_ROWS, as `dense_weight_pack` does). Fewer workers is allowed only for work that is tiny by construction or ordered by a stated numerical contract, with a comment in the emitter saying so. Keep noinline calls, software float (`exact_float_bits`) and integer `/`/`%` out of per-element loops; vectorize lanes with `aie::`. Record worker count, ns per element at two sizes, and how that compares with the measured DMA ceiling. See incidents 3 and 4 below.
- **Numerics are part of done.** Exit code 0 proves nothing about training. Check per-step losses against CPU BF16 and gradient parity (read before `opt.step()`, via `.cpu().float()`) with `tests/npu_tolerance.py`. A gradient bug passed every exit-code gate and only surfaced as NaN after five steps.
- **Speed is measured, not assumed.** Report steady-step wall time, host CPU time and per-dispatch NPU time. `XDNA_LAZY_GRAPH_DEBUG=1` prints `lazy dispatch` lines. Attribute cost before optimizing. Program switches cost about 2 ms, and the compiler's conflict records in the program cache show why a split happened.

- Export one catalogue at build time and load it in the planner: a new op or loss is a catalogue entry, not planner code.
- Use one schedule for forward, dX, dW and optimizer; batch dW after the last dX and split only for a verified resource conflict or measured data-path benefit.
- A program is code plus static hardware configuration, not a forward, backward, dW or optimizer pipeline.
- Configure reusable engines with data (tap tables, modes and shapes), not per-model code.
- Producers write consumers’ layouts; optimizer state stays on the NPU and updates write the readers’ layouts directly.
- Use lazy host views for host-only reads, never for handoffs between NPU engines.
- Compatibility scaffolding is not design; no new environment variables as substitutes for defaults.

## Recorded shortcut incidents (do not repeat)

Each of these passed every numerics gate and was only caught by timing or by the user.

1. **Host-driven streaming (2026-11-21).** The host unrolled and fed tile transfers instead of a resident NPU template plus replay; runs took hours. Rule: NPU-owned movement, actions do not grow with tensor size.
2. **Emulated engines (2026-11-21).** An op ran through another engine's layout plus repack passes. Rule: that is a missing engine.
3. **Single-core engines (2026-11-26).** Max-pool, copy, loss reductions, column bias, adaptive, float_bn ran on core (0,0) with scalar or software-float kernels; max-pool alone was 43% of VGG time.
4. **One core per column (2026-11-26).** The fix for incident 3 spread engines over the 8 row-0 cores and was reported as fixed. 8 of 32 is still incident 3; the rule above now says 32.
5. **Format-only full-tensor passes (2026-11-26).** Dense weights are widened and repacked twice per step (~880 ms of VGG's 1.56 s) instead of Adam writing the needed layouts. Approved fix: dense Adam fusion.

6. **Mode-multiplexed engines (2026-11-26).** One engine (`float_loss`, `float_reduce`) carried unrelated ops (BF16 add, ReLU backward, Adam widen, column sums, dW compact, casts, maps) as RTP-selected loops in one generated core body. Every image paid for every mode's control code (`core_0_2` 3.4–7.6 KB of 16 KB), so unions overflowed and split. Rule: one op family per engine or fragment; an image links only the modes it runs.

7. **"Fixed" reported from an audit, not from measurement (2026-12-01).** Incident 1 was reported as mostly fixed after the static DMA audit. Yet steady steps still sent 3.4–10.9M instruction words in 34–113 launches, with launches up to 523k words. Removing host packs also moved the same work onto the NPU every step (`parameter_pack`), where the host-pack count no longer showed it. Rule: every zoo receipt reports the indicators in the plan’s “What every zoo receipt reports” section (words per launch and per step, launches, distinct images, NPU busy vs ideal math, NPU idle, steady repack launches). An engine is not done while its words grow with tensor size at two sizes. Removing host work is not done if the same work reappears as a per-step NPU pass.

Before reporting an engine as done, check it against every incident above, not only the one being fixed.

## Terminology (avoid the recurring debate)

- **Plan change:** something that alters the agreed direction or rules, such as a new P/F/D optimizer state layout or a change to the numerical contract. Ask the user first.
- **Design-source edit (full recompile):** a change under `xdna_train/_designs/`, such as kernels, engines, fragments or replay emitters. It is normal plan work: catalogue composition, fragments that link only needed code, and automatic splitting of oversized unions are all part of the approved design. Edits are batched only because each one changes the design identity and recompiles every NPU program.
- **Native change:** a host C++ change under `xdna_train/_native/`. It needs a rebuild of the native extension only.

## Vocabulary (agreed with the user, 2026-12-01)

Use these words with exactly these meanings in reports and plans.

- **Step:** one training iteration (forward, loss, backward, optimizer).
- **Launch:** one host call to the NPU. The host submits one instruction list and waits for completion. Logs call it `lazy dispatch`. A launch over the 2 MiB instruction limit is cut into pieces, and each piece counts as a launch.
- **Engine:** an NPU program for one op family (conv forward, dW, Adam, copy, pack...). A **fragment** (attachment) is a small piece of code that rides inside another engine's pass (bias, activation, channel sums).
- **Image (xclbin, context):** the compiled package of engines loaded on the NPU at once. Each image occupies one hardware context. A **switch** is a launch that needs a different image than the previous one.
- **Chain:** several engines run back to back inside one launch, with data handed over on the NPU.
- **Wave:** one repeat of the same data-movement template within a launch.
- **Instruction words:** the size of a launch's instruction list. These are not commands streamed live by the host.
- **Host packing:** the CPU rearranges data into an NPU layout. **NPU repacking:** an NPU pass that only changes layout (incident 5).
- **NPU busy:** the summed launch time of a step. **Host time (NPU idle):** step wall time minus NPU busy.
- **Physical floor:** max(bytes moved / 32 GB/s, useful MACs / active-core peak) for a launch.
- Avoid **"stage"**. It was used for both launch and chain.

## Working rules

- One NPU process at a time, with a memory cap and the gate supervisor (journal fault watch, fail-fast on the first device fault). Give every compile and hardware run a stated budget.
- **Run each expensive test once; analyze saved results.** Per code/design identity, a hardware or model run captures everything a follow-up might need to disk: per-op NPU and CPU BF16/FP32 outputs, dX/dY, parameter gradients and per-dispatch timings. Follow-up questions (other tensors, filters, channel sums, divergence order) are answered offline from those files. Re-run only after a code or design change. Any same-build re-run needs a stated reason the saved data cannot answer, and the parent's OK. (User, 2026-11-27: U-Net was re-run about six times at 8 min each just to print different tensors.)
- **Capture without duplicating (user, 2026-11-30: gates had grown to 135 GB in 7 days, about 20–25 GB per VGG run).** Save the full CPU BF16/FP32 reference tensors once per reference set and point to them. An NPU run saves per-tensor hashes, errors and bounds for every module, gradient and step. It saves full tensors only for failing checks, the first divergence from the reference or between replicas, and the step the question needs. Store raw per-dispatch buffer dumps only for the first differing dispatch and its inputs; hash the rest. Results needed to answer follow-ups still go to disk in this form. A missing tensor is not a reason to rerun without the parent's OK.
- **Cache is scratch; evidence is durable.** `~/.cache/torch-xdna2` (gates, programs, native) may be cleared at any time. After a gate, copy the receipts the plan cites (logs, JSON, summaries, scripts, source tarballs) to `~/programovani/xdna/torch/evidence/gates/<run>/` and cite that path. Commit code and test changes to the branch after each verified milestone. Prune with `tests/prune_cache.py --keep <design>... --keep-native <hash>...`: keep only the current, pinned and still-cited builds. Never keep untracked work only in the working tree or only in the cache.
- Keep **written**, **built**, **host-tested** and **hardware-numerics-passed** distinct in every report.
- Check suspected hardware limits against real evidence: linked code, data and memory-tile reports in the program cache. Do not argue from assumptions.
- Record decisions and milestones in the plan files. Save durable lessons with the memory tools.

## Hardware gate rules (learned 2026-11-30 … 12-01)

- **Freeze both arms.** A (baseline) and B (candidate) each run from a frozen source and harness snapshot plus a pinned native build. Never point B at the live checkout: commits during a gate silently change B.
- **Compile first, untimed.** A warm-up pass per build compiles everything. A timed arm that compiles anything is invalid. The program cache is keyed so that a second process on the same build compiles 0 programs (`a578720`). If it doesn't, treat it as a bug.
- **Coverage fixtures run once per build** (strict numerics and execution census). ABBA timing covers only the five zoo models, over a 12-step steady window. Step 1 is never timed.
- **Timing conditions:** use the performance power profile and fixed physical cores. Sample competing CPU load during every arm and flag arms whose load differed. Measure CPU baselines with the same harness under the same profile; power-saver made them about 25% slower.
- **Memory:** before each arm, check MemAvailable against the measured peak plus headroom. Run under a scoped systemd MemoryMax so a blowup is a named cgroup OOM, not a global kill.
- **Validate inputs before NPU init.** Reference indexes, paths and configs are checked on the host before any hardware run, so a harness bug never costs a hardware run.
- **During fixes, run focused checks on the affected model only.** Run the five-zoo gate plus ABBA once at the end of a group of fixes, reporting the plan’s five indicators.
- **Never end a turn while a gate is running.** Block on it and report the result. Never start a second NPU process.

## Measured hardware facts and performance method (2026-12-01)

- **16 hardware contexts per process.** The 17th image load fails with `ENOSPC`. A step that uses more than 16 images reloads contexts every step (ResNet18: 24 images, 24 creates and destroys per step, 44.7 ms).
- **16 KB of code per core.** Every worker of an image links every engine body of that image (`shared_program.py`, RTP-selected). Unions that exceed 16 KB split into more images, which means more switches.
- **Launch costs:** about 0.22 ms on the same image, about 2.2 ms after a switch. One instruction word costs about 9 ns. Cutting a launch's words by 82% saved 3 ms of 79, so words are rarely the time sink. Words still must not grow with tensor size: buffer limits apply, and so does the host re-upload cost.
- **AIE2P vector FP32** mul/add is not IEEE RNE even for normal inputs. Accumulation uses the accfloat contract (FP32 partials, one final BF16 RNE, fixed deterministic order). There is no fast exact-BF16 matmul (about 16 MAC/cycle emulated, against BFP16 at full rate), so convolutions use BFP16, except depthwise, which uses BF16 with FP32 accumulation.
- **DMA audit:** Read the code for every DMA-emitting loop and fan-out. Use fixed setup plus a resident template and minimal replay; add waves only at named hardware bounds and document each bound in one line. An item counts as fixed only when measurement agrees; neither check alone is enough.
- **Shim limits:** 16 BDs and 4 queue entries per channel, a 1,023 wrap count and a 20-bit word stride. Use memtile data-layout transforms when a layout doesn't fit the shim.
- **Method:** rank work by measured time over the physical floor, not by word counts or correlations. Attribute a slow launch with a matched stub in a focused fixture (same DMA and locks, compute removed) before fixing it. A cross-launch regression of ms against words is not causal evidence (the 27–37 ns/word fit was confounded).
