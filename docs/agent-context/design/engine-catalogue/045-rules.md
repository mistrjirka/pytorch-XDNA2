## Rules

- **Never conclude "keep it on the CPU, it is faster"** while the largest cost in the NPU-enabled measurement is still CPU work, host crossings (packs, syncs, per-layer dispatch) or an unfinished NPU implementation. First break the NPU-mode step down; if the biggest items are CPU or half-finished parts, the fix is to finish the NPU path, not to move the layer to the CPU. (User, 2026-10-27.)
- General mechanisms only. Judge on the benchmark set. No new env vars as substitutes for defaults.
- Any deviation from this plan: give the reason and its effect on the goal, and ask first.
- Short tests. After a design change, parallel-prebuild all cached keys before tests (performance profile for builds, power-saver for timing). One NPU process at a time.

