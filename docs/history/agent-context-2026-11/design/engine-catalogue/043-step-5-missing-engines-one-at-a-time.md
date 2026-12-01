## Step 5: missing engines, one at a time

- Each: standalone hardware test, torch accuracy test vs eager, and no slowdown of the paths that already run on the NPU.
- Accuracy tolerances: check each stage against its own inputs; end-to-end backward through LeakyReLU/ReLU differs from FP64 by 8-16 % under bf16 (mask flips where the input ~ 0), so end-to-end gradient checks need a tolerance chosen for that.
- Order follows the benchmark set's needs: narrow 64-channel layers and C > 128 stats blocks (resnet18, unet), stride 2, max pool / upsample backward, loss pieces, optimizer.
