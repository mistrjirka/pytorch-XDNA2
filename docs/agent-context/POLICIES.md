# Active project rules

> **Newer rules take precedence:** `.agents/skills/xdna-training-goals/SKILL.md` (working rules, incidents 1–7) and `.pi/plans/main7-streaming-execution/plan.md` ("TOP PRIORITY" section and the user's priority order of 2026-12-01: launches over their physical floor → host waits → ResNet structure → instruction streams as a symptom → program switches). The rules below are from November.

These rules summarize the explicitly recorded November 11 verification decision and earlier project principles. For exact wording, open the linked source excerpts.

## Verification (newer policy takes precedence)

- Finish **MAIN step 7** before broad acceptance, full-gate cache prebuilds, or general model-zoo runs.
- During implementation, batch edits and native builds. Run only checks that cover the changed behavior and its necessary program keys.
- User permission (16 November continuation): relevant automated tests may be run, edited, or added throughout this project without asking again. This does not authorize broad gates/prebuilds before MAIN7 completion or waive the verification time limits.
- Aim for **2 minutes** on planner/metadata checks and **5 minutes** on runtime ownership or binding checks, including compilation, but these are not hard rebuild limits. **Project-wide user update (18 November): increase native rebuild and focused-verification timeouts as needed without asking again solely about duration.** The user notes a rebuild may take around an hour; check prior timing notes and preserve/reuse completed cached build artifacts before retrying. This supersedes the earlier requirement to discuss duration exceptions above ten minutes; focused scope and the MAIN7 broad-run boundary remain unchanged.
- For focused failures, rerun only failed, new, or invalidated cases. Preserve existing passing evidence where input hashes match.
- Never restart previously stopped broad jobs merely because they appear in the old log.
- Distinguish **code written**, **native build passed**, **metadata test passed**, and **hardware numerics passed**. They are not equivalent.

Full source: [Verification policy agreed 2026-11-11](./policies/009-verification-policy-agreed-2026-11-11.md). More recent correction: [Minimize verification](./policies/079-user-correction-2026-11-11-minimize-verification.md).

## Design and implementation principles

- Keep mechanisms general across the model and benchmark set.
- Do not conclude that CPU is the preferred execution path while NPU-mode measurements are dominated by host packing, crossings, syncs, or unfinished NPU implementation. Measure and fix the complete path.
- Avoid new environment variables used only to hide an incorrect default.
- Treat unexpectedly large linked AIE code as a likely optimizer or code-generation bug. Investigate when the size is anomalous or blocks residency; don't turn the audit into a separate optimization pass during MAIN7. Check effective flags and generated code for avoidable inlining or unrolling; measure linked code and stack and verify numerics after a fix. Use the catalogue’s dynamic stage-boundary splits for resource limits that remain after that investigation. See [Peano inlining and unrolling](../development.md#kernel-inlining-and-unrolling-peano).
- **Streaming rule (user-agreed 2026-11-21).** Running an op through another engine's kernel and layout, with extra repack, gather or stitch passes, is a missing engine and therefore a shortcut. The number of NPU actions, submissions and instruction bytes per op must not grow with tensor element count; the kernel and DMA loop over the tensor in hardware. Express layout changes as DMA access patterns, not as separate copy passes. Planning memory and time scale with distinct stages, not tiles. Plan and evidence: [`.pi/plans/main7-streaming-execution/plan.md`](../../.pi/plans/main7-streaming-execution/plan.md).
- Run only one real NPU process at a time when hardware tests are required.
- **Time budgets (user correction 2026-11-22).** Give every long compile or hardware run a stated, justified budget per phase, enforced by a watchdog that kills the run and names the offending stream or image (`~/.cache/torch-xdna2/gates/run_budgeted.sh`). Defaults:
  - instruction-stream generation: 60 s each (normal is 3–5 s);
  - single compiler child: 7 min (one image normally takes 1–2 min);
  - whole cold run: 60 min.

  A blanket multi-hour timeout is not allowed. A stream larger than about 1 MB, or one whose size grows with tensor shape, is a defect and must be investigated before the next model run.
- Respect the current source freeze **only if a matching task is actually active**. Old logs are not live locks.

Original source: [Rules and prior development plan](./design/engine-catalogue/README.md) and [verification history](./history/early-work/README.md).

Any historical instruction contradicting the later verification policy is superseded. Confirm current evidence before launching tests.
