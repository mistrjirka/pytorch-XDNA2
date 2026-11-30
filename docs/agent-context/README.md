# NPU project knowledge tree

This is the compact, navigable record for the composable NPU execution project (`torch-xdna2-packed`). The former single 1.16 MB Claude Code plan has been archived without losing any text.

**Read in this order:**

1. [CURRENT.md](./CURRENT.md): latest known status, current work, next step.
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
