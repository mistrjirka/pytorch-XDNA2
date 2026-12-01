---
name: xdna-training-goals
description: Use when planning, prioritizing, judging or reporting torch-xdna2-packed NPU training work, especially when deciding whether a change fits the plan, whether a fix is general, or what "done" means for a model.
---

# torch-xdna2-packed: goal and core values

The authoritative rules are in `docs/agent-context/POLICIES.md`; the current step plan and its evidence are in `.pi/plans/main7-streaming-execution/`. This skill names the goal and the judgments that keep coming up. It does not replace those files.

## Goal

A general, reusable PyTorch training backend for the AMD XDNA2 NPU. For **any** network, a steady training step must run on the NPU and be faster than the CPU BF16 baseline, without host packing, crossings or emulated engines. Zoo models (StyleNet, VGG, ResNet, U-Net, autoencoder) are verification cases, not the scope. A fix that only helps one model's shapes is incomplete. Each change should name the class of networks it fixes.

## Core values

- **NPU-owned data movement.** The host plans, patches addresses and dispatches. It must not pack, unroll or feed tensor data. Same-geometry work is one resident template plus replay. Actions, submissions and instruction bytes must not grow with tensor size. Unrolling repeated streams has always measured worse; do not reintroduce it, even across stages.
- **No shortcuts or silent fallbacks.** Running an op through another engine plus repack passes is a missing engine. An unsupported case fails explicitly. A CPU fallback is not success, and neither is a silent default such as an unbound port landing on scratch memory.
- **Use the whole array: all 32 cores (4 rows × 8 columns).** An engine whose independent work items (sheets, rows, slabs, chunks) run on fewer cores than the array has is unfinished, even when numerics are exact. One core per column (8 of 32, row 0 only) is the same shortcut, not a fix; rows 1–3 are fed through memtile row packets (`broadcast_split_dataflow` PACKET_ROWS, as `dense_weight_pack` does). Fewer workers is allowed only for work that is tiny by construction or ordered by a stated numerical contract, with a comment in the emitter saying so. Keep noinline calls, software float (`exact_float_bits`) and integer `/`/`%` out of per-element loops; vectorize lanes with `aie::`. Record worker count, ns per element at two sizes, and how that compares with the measured DMA ceiling. See plan.md "Shortcut found 2026-11-26".
- **Numerics are part of done.** Exit code 0 proves nothing about training. Check per-step losses against CPU BF16 and gradient parity (read before `opt.step()`, via `.cpu().float()`) with `tests/npu_tolerance.py`. A gradient bug passed every exit-code gate and only surfaced as NaN after five steps.
- **Speed is measured, not assumed.** Report steady-step wall time, host CPU time and per-dispatch NPU time. `XDNA_LAZY_GRAPH_DEBUG=1` prints `lazy dispatch` lines. Attribute cost before optimizing. Program switches cost about 2 ms, and the compiler's conflict records in the program cache show why a split happened.

## Recorded shortcut incidents (do not repeat)

Each of these passed every numerics gate and was only caught by timing or by the user.

1. **Host-driven streaming (2026-11-21).** The host unrolled and fed tile transfers instead of a resident NPU template plus replay; runs took hours. Rule: NPU-owned movement, actions do not grow with tensor size.
2. **Emulated engines (2026-11-21).** An op ran through another engine's layout plus repack passes. Rule: that is a missing engine.
3. **Single-core engines (2026-11-26).** Max-pool, copy, loss reductions, column bias, adaptive, float_bn ran on core (0,0) with scalar or software-float kernels; max-pool alone was 43% of VGG time.
4. **One core per column (2026-11-26).** The fix for incident 3 spread engines over the 8 row-0 cores and was reported as fixed. 8 of 32 is still incident 3; the rule above now says 32.
5. **Format-only full-tensor passes (2026-11-26).** Dense weights are widened and repacked twice per step (~880 ms of VGG's 1.56 s) instead of Adam writing the needed layouts. Approved fix: dense Adam fusion.

6. **Mode-multiplexed engines (2026-11-26).** One engine (`float_loss`, `float_reduce`) carried unrelated ops (BF16 add, ReLU backward, Adam widen, column sums, dW compact, casts, maps) as RTP-selected loops in one generated core body. Every image paid for every mode's control code (`core_0_2` 3.4–7.6 KB of 16 KB), so unions overflowed and split. Rule: one op family per engine or fragment; an image links only the modes it runs.

7. **"Fixed" reported from an audit, not from measurement (2026-12-01).** Incident 1 was reported as mostly fixed after the static DMA audit. Yet steady steps still sent 3.4–10.9M instruction words in 34–113 launches, with launches up to 523k words. Removing host packs also moved the same work onto the NPU every step (`parameter_pack`), where the host-pack count no longer showed it. Rule: every zoo receipt reports the indicators in the plan's "TOP PRIORITY" section (words per launch and per step, launches, distinct images, NPU busy vs ideal math, NPU idle, steady repack launches). An engine is not done while its words grow with tensor size at two sizes. Removing host work is not done if the same work reappears as a per-step NPU pass.

Before reporting an engine as done, check it against every incident above, not only the one being fixed.

## Terminology (avoid the recurring debate)

- **Plan change:** something that alters the agreed direction or rules, such as a new P/F/D optimizer state layout or a new fallback. Ask the user first.
- **Design-source edit (full recompile):** a change under `xdna_train/_designs/`, such as kernels, engines, fragments or replay emitters. It is normal plan work: catalogue composition, fragments that link only needed code, and automatic splitting of oversized unions are all part of the approved design. Edits are batched only because each one changes the design identity and recompiles every NPU program.
- **Native change:** a host C++ change under `xdna_train/_native/`. It needs a rebuild of the native extension only.

## Working rules

- One NPU process at a time, with a memory cap and the gate supervisor (journal fault watch, fail-fast on the first device fault). Give every compile and hardware run a stated budget.
- **Run each expensive test once; analyze saved results.** Per code/design identity, a hardware or model run captures everything a follow-up might need to disk: per-op NPU and CPU BF16/FP32 outputs, dX/dY, parameter gradients and per-dispatch timings. Follow-up questions (other tensors, filters, channel sums, divergence order) are answered offline from those files. Re-run only after a code or design change. Any same-build re-run needs a stated reason the saved data cannot answer, and the parent's OK. (User, 2026-11-27: U-Net was re-run about six times at 8 min each just to print different tensors.)
- **Capture without duplicating (user, 2026-11-30: gates had grown to 135 GB in 7 days, about 20–25 GB per VGG run).** Save the full CPU BF16/FP32 reference tensors once per reference set and point to them. An NPU run saves per-tensor hashes, errors and bounds for every module, gradient and step. It saves full tensors only for failing checks, the first divergence from the reference or between replicas, and the step the question needs. Store raw per-dispatch buffer dumps only for the first differing dispatch and its inputs; hash the rest. Results needed to answer follow-ups still go to disk in this form. A missing tensor is not a reason to rerun without the parent's OK.
- **Cache is scratch; evidence is durable.** `~/.cache/torch-xdna2` (gates, programs, native) may be cleared at any time. After a gate, copy the receipts the plan cites (logs, JSON, summaries, scripts, source tarballs) to `~/programy/torch-xdna2-evidence/gates/<run>/` and cite that path. Commit code and test changes to the branch after each verified milestone. Prune with `tests/prune_cache.py --keep <design>... --keep-native <hash>...`: keep only the current, pinned and still-cited builds. Never keep untracked work only in the working tree or only in the cache.
- Keep **written**, **built**, **host-tested** and **hardware-numerics-passed** distinct in every report.
- Check suspected hardware limits against real evidence: linked code, data and memory-tile reports in the program cache. Do not argue from assumptions.
- Record decisions and milestones in the plan files. Save durable lessons with the memory tools.
