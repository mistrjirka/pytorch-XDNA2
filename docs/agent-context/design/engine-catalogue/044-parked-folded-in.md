## Parked / folded in

- torch.compile / AOTAutograd: not needed (user, 2026-10-27), the lazy graph is the capture. Optional later layer only if per-op Python/dispatch overhead stays large after replay.
- P6 (BN backward inside dX): parked, research agrees BN backward is its own engine.
- P3 upsample fold: spike proven (layout-changing epilogue works), NPU time not lower; reuse its drain pattern, no integration now.
- Old step 3 per-pack items: replaced by the layout contract (step 2) and the engine work (step 5).

