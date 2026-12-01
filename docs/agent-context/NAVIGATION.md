# How to navigate and maintain this knowledge tree

## Find the right information

| Your question | First file | Next file |
|---|---|---|
| What should be done next? | [plan.md](../../.pi/plans/main7-streaming-execution/plan.md), "TOP PRIORITY" section | [xdna-training-goals skill](../../.agents/skills/xdna-training-goals/SKILL.md) |
| What was the status in mid-November? | [CURRENT.md](./CURRENT.md) (16 Nov snapshot) | Latest [updates](./updates/README.md) |
| Which rules must this work follow? | [POLICIES.md](./POLICIES.md) | [Original policy records](./policies/README.md) |
| Why was a design chosen? | [Architecture](./design/architecture/README.md) | [Engine catalogue and optimizer design](./design/engine-catalogue/README.md) |
| Where is an old test, commit, failure, or task ID recorded? | [History](./history/README.md) | [B5 worklog](./history/b5-implementation/README.md) or [step 7 dW](./history/step7-dw/README.md) |
| How do I recover the original plan exactly? | [Archive guide](./archive/README.md) | [Manifest](./archive/manifest.json) |

Use the subject indexes and then one leaf file. Each index gives **original source line numbers**, so evidence can be traced to the original plan.

When a filename or test ID is known, search the tree rather than loading all files:

```bash
rg -n 'gradient_expression_hardware_v4' docs/agent-context --glob '!original-*.md' --glob '!manifest.json'
```

## Where to write new information

- **Small current summary**: update `CURRENT.md` with the observed result, verified state, blocker, and next action. Keep it short.
- **Routine progress, commands, failures, and measurements**: append a dated, factual entry in `updates/YYYY-MM-DD/notes.md`. Make the day's folder if needed. Link to relevant code, log, and existing topic.
- **New design or durable decision**: add or amend a focused file under `design/` or `policies/`. Date the decision and explain the rationale. Do not copy the entire worklog.
- **Superseded detail**: leave the historical note intact. Mark the new status in CURRENT.md or in the newer topic document.
- **Original material**: treat all extracted leaf files, `archive/original-*.md`, and `archive/manifest.json` as immutable. The files are exact excerpts, not rewritten documentation.

For each new daily entry, record the work area, observed result, test command and duration when available, whether changes are committed, the remaining blocker, and the next action. Distinguish **verified**, **unverified**, **failed**, **in progress**, and **historical**.

Do not append status reports to `~/.claude/plans/typed-greeting-shore.md`. It is a short pointer. Claude Code attached the former giant plan repeatedly during automatic compaction, which inflated context and caused cache rewrites.

## What is archival and what is current

All source excerpts are **snapshots of the original plan**, including stale instructions such as broad verification steps, old pending tasks, and previous "next" actions. Newer policies take precedence. Do not infer that a historical task is still running.

The current summary records the *last known status*, not a fresh re-test. Check Git status, task processes, and test artifacts before changing code or claiming success.

## Verify that nothing was lost

Run this from the repository root:

```bash
python3 -B docs/agent-context/tools/verify_archive.py
```

This checks every leaf file, order, size, SHA-256 digest, and the complete reconstructed document against the immutable original. For a second full copy, use `--output /path/to/recovered-plan.md`. Do not overwrite the short live plan pointer with the huge original.

The original is also backed up under `~/.claude/plans/backups/` during migration.

## Operational recommendation

Start future Claude Code work in the repository directory, not the parent directory. Open CURRENT.md and POLICIES.md, then only the needed leaf topic. A fresh session is preferable to resuming the old ~1.3 GB transcript, because the transcript still contains its original large context.
