### Cleanup findings (2026-10-25)

- Removed the separate activation/BN backward modes. They were not the planned producer/consumer fusion. P6 remains open.
- Retained channel-block views of multi-block outputs as NPU prologue inputs. Whole multi-block inputs still need a pack.
- Lab04 audit before final cleanup: 58 forward and 8 backward piece packs, plus one dW pack per step. With direct input/prologue disabled for diagnosis: 66 forward and 58 backward piece packs, plus two dW packs. This combined comparison also disables the seven existing activation epilogues.
- P1/P2 prologue, materialize and multi-source counters were all zero in the selected lab04 paths. Implemented optional paths are not additional pack removal in this workload.
- Deferred cache sync left pack/materialization counts unchanged and moved about 15 ms of cache work to first CPU readers. Three ABBA rounds were slower, 399.89 vs 393.82 ms median. Parked this change until fused NPU consumers can avoid those CPU reads. No backward selector added.
- `unpack_sync` counts cache operations, not full NCHW unpacks. The `unpack` scope also includes channel statistics. Raw-row materializations are only a partial count because lazy values can contain rows too.

- Final layout-only tests and full quick_check passed. Final ABBA medians were 389.64 vs 399.295 ms, but placement changed in one run. Do not attribute the difference to pack removal. Final audit: 54 forward and 8 backward piece packs with a CPU head, plus one dW pack. P6 remains open.

