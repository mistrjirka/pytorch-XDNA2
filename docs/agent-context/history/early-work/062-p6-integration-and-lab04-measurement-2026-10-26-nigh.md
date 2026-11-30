### P6 integration and lab04 measurement (2026-10-26 night, uncommitted)

- Integrated in the repository (designs + backend): BatchNorm backward with channel sums (epilogue or host act backward) returns a pending gradient; NPU dX (`_bn` K32 stream, also with the epilogue) and dW (`_bn` dW stream) apply it; any other reader writes it on the host. Tests: `tests/run_bn_fused.py` (counters + accuracy vs fp32 equal to eager), quick_check all OK, K32 packer bit-exact.
- lab04 audit, first kernels: 10 pending, 9 fused dX, 9 fused dW, 1 host write per step. Host BN work -25 ms, but step 656 vs 411 ms: dX host wait 41 -> 145 ms, dW 67 -> 147 ms.
- Cause 1 (fixed): BN math in emulated fp32 (16 lanes). Now dx = A g + B x + C with A, B as bf16 hi+lo, four native bf16 MACs. lab04 64x64 dX piece 11.2 -> 6.1 ms (plain K64 2.0), dW pass 36.3 -> 24.8 ms (plain 10.2). Exact vs control within 4e-4.
- Cause 2 (open): K32 stream with one group in flight: 4.8 ms per piece with BN math off vs 2.0 plain. Two groups need 22 shim BDs per column (16 exist) unless the memtile splits g and x per core (MLIR patch).
- Decision needed from the user before further work: the host BN pass with epilogue sums costs only ~0.8 ms per layer, so the consumer fusion must cost < ~1 ms extra per layer to pay.

