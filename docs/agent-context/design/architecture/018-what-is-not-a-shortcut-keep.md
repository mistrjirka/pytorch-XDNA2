### What is not a shortcut (keep)

- Engines configured by data: tap tables, modes, shapes (max pool as the conv tap walk with max, 4x4 / stride 2 / 1x1 as tap classes, Linear as a 1x1 conv over a folded batch). This is the universality decision (2026-10-30), not a hack.
- Sharing one data path (window, broadcast, output) among engines that run at different times.
- Lazy host views (pending host writes) for tensors only the host might read.
- CPU execution of ops no engine supports yet, as long as the plan report names it as missing coverage.

