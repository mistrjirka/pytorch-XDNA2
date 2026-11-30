### Sum engine spike and benchmark-set census (2026-10-27, AC)

- Sum engine (scratch `~/.cache/torch-xdna2/p3_prototype_sources/ew/`): materialize mode with n sources summed, bit-exact, core 9024 B, 1.39 ms for B16 64x64 C128 (bandwidth bound, CPU add 0.95 ms). Not integrated: gradient adds cost 0.1-1.8 ms per step on the zoo models => only worth it inside a multi-stage program.
- Gotcha: the step autotuner needs 20-60 steps (CPU-only trial steps meanwhile). `--warmup 12` timings include trials. Profile only after `device.autotune_result()` is set.
- Steady state, step ms (mode 2 all NPU / 1 no dW / 0 CPU only): resnet18 82/81/72 -> CPU; unet 138/197/80 -> CPU; conv_autoencoder 38/37/38 -> mode 1; vgg11_128 201/219/219 -> NPU; style_net 138/169/206 -> NPU (96 after placement tuning).
- So today the NPU pays off only for wide, large-grid convs. unet forced to mode 2: 113 ms, of which NPU conv paths ~48 ms host time (NPU wait 27, pack 9.6, syncs 5), CPU conv backward 36 ms (shapes placed on CPU), BN/pool/act ~15 ms.
- Implication: the multi-stage program must also cover the small/narrow layers (stem 3->32, 32-64 channels, 8x8 and smaller grids), where per-dispatch cost and 128-channel padding dominate. Step 3 targets: unet and resnet18 shapes, not only lab04.

