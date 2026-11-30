## Status of the master plan

| Item | Status | Note |
|---|---|---|
| A1 record every op (`XDNA_LAZY_GRAPH`) | done | default off, ABBA tie: keep or delete is open (E2) |
| A2 consumer lookahead | done | small effect (VGG unpack overlap, skipped BN stats) |
| A3 execute while recording, capture/replay, grouped NPU submits | **open** | dW-scheduling part built for dW mode, which is off |
| Stage 7 forward prologue | built | P1 supplies the NPU dW input. P2 measurements select packed inputs in lab04. |
| Stage 7b (lazy bias, pool on rows, loss cat in place) | partly done | cat producers into one buffer, upsample: open |
| Stage 8 BN stats on core | parked | +0.17 ms per dispatch, unpark trigger below |
| Stage 9a dX epilogue | done | lab04 neutral |
| Stage 9b BN backward on NPU, gradient-sum epilogue | **open** | its 5-BO blocker is gone (any-BO DDR_PATCH) |
| Stage 10 one program | **changed** | Separate dW program stays. User approved removing dW-on-conv for the P1 code space. |
| Stage 11 stride 2, CPU convs | done | stride-2 dW s2, 1x1 on NPU, stem placement measured |
| Layout steps 1-2 | done | |
| Layout step 3 multi-source, upsample fold | partly built | P2 multi-source is built. P3 upsample fold remains open. |
| Conv core speed (kernel, L1 tile) | partly done | d4b940f scratch conversion. Window-once conversion blocked by the compiler. 128x64 tile needs a user decision |
| E1 autotuner drop | done | |
| E2 switch pruning, default re-tuning | partly done | 9a3bedd removed 2 switches |
| Power per stage (package power) | **open** | not recorded consistently |

