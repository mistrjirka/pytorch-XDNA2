# torch-xdna2

Train BF16 PyTorch models on AMD Ryzen AI XDNA2 (Strix) using `torch.device("xdna")`.
**Alpha:** operator coverage and performance depend on your model.

## Requirements

- Linux with a working `amdxdna` driver and an XDNA2 / Strix NPU.
- AMD XRT runtime and development headers, plus a C++20 compiler with OpenMP.
- Python 3.12 to 3.14 and PyTorch 2.14.x.

Tested on a Ryzen AI 9 365 with XRT 2.21.75, PyTorch 2.14.1 and Python 3.12.
The Python package does not install the driver or XRT.

## Install

In a virtual environment with your preferred PyTorch 2.14.x build:

```bash
uv pip install "git+https://github.com/mistrjirka/pytorch-XDNA2.git"
```

For pip, replace `uv pip install` with `python -m pip install`.

The first import checks system dependencies, builds the native extension, and
prepares a private [IRON / Peano compiler](docs/usage.md#convolution-compiler)
for general 3x3 convolution. Its pinned wheels download about 410 MB once, plus
Python 3.12 if needed. Your training environment is unchanged; no compiler
activation or path configuration is needed.

Install the driver/XRT and build tools using the [Arch, Ubuntu or Fedora guide](docs/system-dependencies.md).
Missing prerequisites produce actionable warnings on import. `torch-xdna2-doctor`
checks them without loading the backend or downloading anything. To disable
automatic downloads, set `XDNA_AUTO_SETUP=0` before import.

Check the installation:

```bash
python -m xdna_train
```

Look for `xdna_available=True`. See [setup and troubleshooting](docs/usage.md)
for offline use, XRT paths and build failures.

## Train

A complete training step with synthetic inputs:

```python
import torch
import xdna_train

xdna_train.register_xdna_device()
device = torch.device("xdna")
model = torch.nn.Conv2d(128, 128, 3, padding=1).bfloat16().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
x = torch.randn(16, 128, 36, 36, dtype=torch.bfloat16, device=device)
target = torch.zeros_like(x)

optimizer.zero_grad(set_to_none=True)
loss = torch.nn.functional.mse_loss(model(x).float(), target.float())
loss.backward()
optimizer.step()
print("loss:", loss.item())
```

For an existing model, move its parameters and inputs to `xdna` and use BF16 for
floating-point inputs. Keep class labels and token indices integer. The normal
forward, loss, backward and optimizer calls remain the same.

## Performance and limits

Non-scalar operations must run on the NPU or fail by name. Adam updates run on the NPU; the host handles Adam step counters, BatchNorm `num_batches_tracked` and `.item()` reads. Some legacy CPU paths still need to be removed, and the current counters do not cover every override.

Performance work is ongoing. The December 1 handoff describes a roughly 2–11× slowdown vs CPU BF16. The latest full ABBA (`f510100`) and fresh CPU BF16 timings under the performance profile are below. No zoo model beats CPU yet.

| Model | NPU steady step (ms) | CPU BF16 (ms) |
|---|---:|---:|
| AE | 270 | 36 |
| ResNet18 | 591 | 69 |
| U-Net | 542 | 103 |
| StyleNet | 528 | 291 |
| VGG11 | 954 | 342 |

These arms span about 1.8–8.6×. See the [current plan](.pi/plans/main7-streaming-execution/plan.md#start-here) for the measurements and remaining work.

- General NPU convolutions use BFP16 and assume finite operands. Check loss and gradients for your model; see [numerical limits](docs/compatibility.md).
- Concurrent NPU processes can exhaust hardware contexts and fail to initialize.
- Import installs allocator and optimizer hooks and changes backward threading
  on the importing thread. See [runtime behavior](docs/usage.md#runtime-behavior).

When benchmarking, include `optimizer.step()` or explicitly read the gradients.
`torch.xdna.synchronize()` alone does **not** execute deferred weight gradients.

## Documentation and help

- [Usage and troubleshooting](docs/usage.md): setup, tuning and runtime behavior.
- [Compatibility](docs/compatibility.md): coverage and numerical limits.
- [Current performance](.pi/plans/main7-streaming-execution/plan.md#current-status-2026-12-01): five-zoo results and remaining work.
- [Development](docs/development.md): tests, local builds and backend architecture.

For bugs, [open an issue](https://github.com/mistrjirka/pytorch-XDNA2/issues) with a
minimal example, tensor shapes and dtypes, hardware/software versions, and the
output of `python -m xdna_train`. Include power settings and full-step timings for
performance reports.

## License

[MIT](LICENSE). Bundled components retain their own licenses; see
[third-party notices](THIRD_PARTY_NOTICES.md) and [LICENSES](LICENSES/).
