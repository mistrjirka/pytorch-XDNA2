### Part 3: dW (separate program, batched after the last dX)

- **P8.** Overlap the host partial-sum with the next dW pass (22 x 0.25 ms NPU idle): -5.6 ms.
- **P9.** Layers with 64 output channels: split pixels between core row pairs instead of computing dropped channels (conv11 dW 23.4 ms, ~38 % useful). Measure the floor first.
- **P10.** Several small passes per dispatch (14 ResNet passes, ~0.15 ms fixed each): ~2 ms.
- Kernel tuning: at most ~27 % of the dW program (MAC loop bound, 128-pixel steps need ~73 KB L1). Only after P8-P10.
- dW mode (`XDNA_DW_ON_CONV`): keep off. Delete in E2 unless gap scheduling (P7) shows a gain.

