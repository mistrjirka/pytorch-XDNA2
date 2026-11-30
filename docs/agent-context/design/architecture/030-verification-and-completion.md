### Verification and completion

- Pure partition tests: backward-tail + dW + Adam fit together, a real overflow forces a cut, shared helpers count once, an unused engine is absent, a resource conflict forces a split, a host flush preserves program reuse, and steady-step boundary cost is included.
- Chunk-interface tests: a shared prologue/epilogue preserves padding, dtype, statistics and saved-value semantics with more than one compatible engine. Keep full barriers between dependent stages.
- Hardware tests: mixed engine stages in one program where feasible, required splits where not, direct producer/consumer layouts, unchanged numerical results, and repeated dispatch without stale parameters or lock state.
- Training regression: forward and backward, Adam/AdamW, changed weights, state reads, clipping, accumulation and replay. Use short tests across different shapes and the benchmark model set, not resnet18 alone.
- Inspect linked binaries and resource manifests: unselected engines have no computational body, and a program without conv does not carry conv code by default.
- Record program boundaries and switch counts from actual execution. No promised switch-count or speed target before composition is implemented. Use ABBA with at least two rounds in power-saver only for performance decisions, particularly Case B.
- Rollback: retain the tested entry points during migration and keep changes in coherent commits. On failure, restore the previous verified implementation and its matching source/toolchain cache. Never mix old programs with new streams.
- Put lasting interface constraints and hardware gotchas in code comments and repository docs. This plan is implementation tracking, not permanent documentation.

