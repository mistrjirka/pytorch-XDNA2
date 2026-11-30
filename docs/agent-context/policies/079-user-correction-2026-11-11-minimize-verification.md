## User correction 2026-11-11: minimize verification

The user again objected to hours of verification after small changes. This overrides the pending verification cadence above. Broad prebuild task btkyp68b6 was STOPPED. Do not resume it automatically or treat its interrupted artifacts as verified. Continue implementation without per-edit verification. Use only minimal focused checks for changed behavior, no checks for docs/test-list edits, and only actual needed keys for focused hardware. Defer gate-wide cache rebuilding and the single full gate until the agreed implementation batch is complete. Retain existing evidence instead of adding verifier layers or exhaustive private proof variants. Power-saver restored.

