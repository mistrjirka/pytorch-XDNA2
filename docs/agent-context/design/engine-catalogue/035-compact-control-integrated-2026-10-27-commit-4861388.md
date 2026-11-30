### Compact control integrated (2026-10-27, commit 4861388)

- Repository conv design now 8.8 KB per core (was 14.2). 354 streams rebuilt (new hash 58f919be59106231), targeted conv tests and quick_check OK.
- Benchmark set ABBA x2, battery, power-saver, median ms old -> new: resnet18 74.8 -> 73.2, vgg11_128 189.0 -> 188.5, unet 105.2 -> 103.2, conv_autoencoder 35.6 -> 36.8, style_net 180.8 -> 186.8, lab04 405.9 -> 406.3. Equal within noise (style_net maybe +3 %, recheck on AC).
- Gotcha: with `XDNA_CONV3X3W_DIR` pointing at an old cache, the backend builds missing keys from the CURRENT design into it => mixed cache, `fatal_error_app_module`. Discover keys with the same warm-up as the timing run, prebuild both dirs from their own design (`prebuild.py ... [design]`).
- Next: elementwise engine spike in the same program (gradient add first).

