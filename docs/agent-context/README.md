# NPU project knowledge tree

This is the compact, navigable record for the composable NPU execution project (`torch-xdna2-packed`). The former single 1.16 MB Claude Code plan has been archived without losing any text.

> **Since 2026-11-21 the current plan, status and priorities live in [`.pi/plans/main7-streaming-execution/plan.md`](../../.pi/plans/main7-streaming-execution/plan.md) (see its "TOP PRIORITY" section), and the working rules in [`.agents/skills/xdna-training-goals/SKILL.md`](../../.agents/skills/xdna-training-goals/SKILL.md). Read those first.** This tree is the history up to mid-November.

**Read in this order:**

1. [CURRENT.md](./CURRENT.md): status snapshot of 16 November 2026 (historical).
2. [POLICIES.md](./POLICIES.md): active project constraints and verification rules.
3. [NAVIGATION.md](./NAVIGATION.md): how to find topics, record updates, and recover history.
4. Open a **specific** topic below. Do not load the entire archive into an LLM context.

| Need | Open |
|---|---|
| Latest implementation and tests | [Dated updates](./updates/README.md) |
| Overall design and implementation choices | [Architecture and design](./design/README.md) |
| Detailed historical implementation evidence | [Historical worklogs](./history/README.md) |
| Original project decisions and verification rules | [Original policy excerpts](./policies/README.md) |
| Unmodified complete source and checksums | [Archive](./archive/README.md) |

The data split is **lossless**: 81 original heading sections were moved into 130 ordered leaf files. Original source line numbers and SHA-256 checksums are recorded in [archive/manifest.json](./archive/manifest.json).

**Rule:** Do not append progress reports to this README, to `CURRENT.md`, or to the Claude Code plan pointer. Use a dated update, and change CURRENT.md only when the current status materially changes.
