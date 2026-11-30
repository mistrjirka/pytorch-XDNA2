## Step 3: remove the largest exposed item, one mechanism at a time

- Order by exposed ms from step 2. Expected candidates and mechanisms (confirm with step 2 first):
  - NPU -> NPU incompatible format: producer writes the layout its NPU consumer reads (margin, zeroed borders or a consumer prologue that masks them, one block per consumer view), so a conv output feeding a non-prologue conv needs no pack.
  - `upconv1` / `upconv2`: P3 upsample fold (4 phase convs on the small grid) with P2 multi-source for the cat.
  - `conv11`: P2 multi-source; the 3-channel image source as a small NPU-readable host block.
  - `conv1`: stride-2 phase read from the producer's rows.
  - backward dY packs and the 76 unpack syncs: find the CPU readers between NPU engines and give them the NPU layout or remove the read.
- Each mechanism: standalone hardware test first, then torch test that asserts the pack counter dropped and results match, then lab04 ABBA (power-saver, `XDNA_NPU_MODE=2`). Keep it only if the step time drops; if a mechanism adds NPU time on the dX/forward chain, stop and report before going on.

