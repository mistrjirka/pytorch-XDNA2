## Step 2: exposed-pack audit (measure before building)

- Extend the restored scratch audit (`p6/pack_audit.py`, timeline spans) to classify every pack/unpack/sync span per layer:
  - producer kind: NPU conv rows (raw, with borders), host rows, NCHW host tensor, lazy segment (cat/upsample/act);
  - consumer kind and the reason the direct read was refused (log the `conv_direct_input` / `conv_prologue_input` / `conv_multi_input` rejection reason: border rows, block_stride, strips, narrow, upsample, < 64 channels, measured choice = packed);
  - exposure: pack time minus the NPU piece run it overlaps (main-thread wait vs pack overlap from the existing `npu_conv3x3w.*` spans).
- Output one table: layer, phase, kind (host->NPU or NPU->NPU incompatible), reason, ms, exposed ms.
- Baseline numbers to beat (411 ms step): packs 52 ms (conv11 12.3, upconv1 10.3, vgg 9.5, conv1 5.9, bwd 5.8, res0-6 4.4, upconv2 2.4, conv2 1.6), unpack syncs 14 ms, unpacks 8.5 ms.

