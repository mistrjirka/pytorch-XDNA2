## Rules

- General mechanisms only. Judge on the benchmark set. No new env vars as substitutes for defaults.
- Any deviation from this plan: give the reason and its effect on the goal, and ask first.
- Short tests. After a design change, parallel-prebuild all cached keys before tests (performance profile for builds, power-saver for timing). One NPU process at a time.
