# torch-xdna2

A PyTorch backend for the AMD XDNA2 NPU in Ryzen AI (Strix) laptops. It adds a `torch.device("xdna")` that trains BF16 models with the usual PyTorch calls:

```python
import torch
import xdna_train

device = torch.device("xdna")
model = MyModel().bfloat16().to(device)
x = x.bfloat16().to(device)

y = model(x)
loss = loss_fn(y, target.bfloat16().to(device))
loss.backward()
optimizer.step()
```

The model code does not change. Operations the NPU cannot run execute on the CPU over the same XRT-backed memory, so every PyTorch op works on the device.

Status: alpha. Only BF16 training is a performance target. FP32 tensors work through CPU paths and are not accelerated.

## Performance

The backend aims to be at least as fast as PyTorch CPU BF16 on every model, and faster where the NPU can help. Most of the speedup on small models comes from the host side (see [what makes it faster](#what-makes-it-faster)); the NPU itself runs 3x3 convolutions and a few matrix shapes.

Setup: Ryzen AI 9 365, XRT 2.21.75, PyTorch 2.14.1, Python 3.12, BF16, AC power, 16 CPU threads. Each model trains for 10 timed steps after 24 warmup steps, CPU and XDNA in separate processes, two ABBA rounds. Times are the median step.

| Model | Input (batch) | CPU ms | XDNA ms | Speedup |
|---|---|---|---|---|
| resnet18 | 3x64x64 (32) | 53.7 | 46.6 | 1.15x |
| resnet18 | 3x224x224 (8) | 98.2 | 84.7 | 1.16x |
| vgg11 | 3x128x128 (8) | 225.0 | 173.3 | 1.30x |
| mobilenet_v3_small | 3x96x96 (32) | 55.8 | 57.4 | 0.97x |
| 3-level U-Net | 3x96x96 (8) | 69.1 | 48.4 | 1.43x |
| Transformer encoder, 4 layers, d=256 | 128 tokens (16) | 87.0 | 83.4 | 1.04x |
| MLP 784-1024-1024-10 | 784 (256) | 3.8 | 3.3 | 1.16x |
| LSTM, 2 layers, 256 hidden | 64x64 (32) | 18.6 | 18.0 | 1.03x |
| 1-D conv audio classifier | 16000 samples (16) | 26.1 | 24.6 | 1.06x |
| Conv autoencoder | 3x128x128 (16) | 27.3 | 27.2 | 1.01x |
| Embedding + MLP | 64 tokens (128) | 5.5 | 2.7 | 2.03x |
| NIS style-transfer net (MyNet) | 3x36x36 (40) | 145.3 | 93.0 | 1.56x |

Geometric mean over the 12 models: 1.21x. Data: `benchmarks/results/zoo_fae72c2_ac.json`; reproduce with `python benchmarks/model_zoo.py --rounds 2`. Run-to-run noise on a laptop is about 5 to 10 percent, so mobilenet_v3 (0.97x), the conv autoencoder and the LSTM should be read as equal to the CPU. The losses of the two devices match in the first step and stay close afterwards (the fused optimizer rounds slightly differently in BF16).

Real training scripts, measured with the scripts' own model, loss and optimizer:

- NIS `style_transfer.py` (MyNet, batch 40, 36x36, VGG loss, Adam): 1.33x to 1.39x faster per training step than CPU BF16 in two ABBA runs (171.8 to 128.8 ms on 2026-10-10, 187.7 to 135.5 ms on 2026-10-13, one round). `benchmarks/nis_style_transfer.py` runs this comparison.
- Full-frame DRIVE segmentation, `MyNet(3,1,7)`, batch 4, 584x564, training plus validation: about 1.4x faster end to end in an earlier measurement (0.151 to 0.155 it/s on CPU, 0.210 to 0.212 it/s on XDNA). It has not been re-run since the cleanup of 2026-10-12; details are in [docs/OPTIMIZATION_LOG.md](docs/OPTIMIZATION_LOG.md).

These numbers describe one machine and these workloads. They are not a general claim.

### What makes it faster

- **Backward pass on the calling thread.** PyTorch runs the backward pass of a non-CPU device on its own thread with its own OpenMP pool, which competes with the forward pool for cores. The backend turns that off (`XDNA_AUTOGRAD_THREAD=1` restores it). It moved the MLP, embedding and mobilenet models from slower than the CPU to equal or faster (MLP 8.0 to 3.8 ms, embedding 11.3 to 5.9 ms, mobilenet 60 to 49 ms).
- **CPU islands for LSTM and GRU.** On a custom device PyTorch decomposes an LSTM into thousands of small ops. The backend runs the fused oneDNN kernel instead, on zero-copy views of the same memory.
- **Fused optimizers.** Adam, AdamW and SGD use PyTorch's fused kernels by default.
- **NPU convolutions.** 3x3, stride 1, padding 1 convolutions run on the NPU for forward, input gradient and weight gradient (the `conv3x3w` family). Small ones stay on the CPU, because the NPU call has a fixed cost of about 0.5 ms and the weight-gradient program costs a 2.6 ms hardware-context switch.
- **A step autotuner.** The first optimizer that trains XDNA parameters times whole training steps in three modes (all NPU, NPU without weight gradients, CPU only) and keeps the fastest. It decides on the 21st optimizer step, or later if kernels are still compiling. `xdna_train.autotune_result()` shows the choice.

### Where the NPU is not used

The NPU executes only: 3x3 convolutions as above (up to 36 columns per pass; wider images run as vertical strips), three fixed bf16 matrix shapes (256x768x3072, 256x3072x768, 3072x256x768), and the full-frame DRIVE decoder programs. Transformers, MLPs, LSTMs, depthwise and 1x1 convolutions, normalization and elementwise ops run on the CPU. The 1.04x of the transformer comes from the host-side changes above, not from the NPU.

NPU convolutions use BF16 activations with BFP16 weights and operands. The relative error against FP32 is about 1 percent, against 0.2 percent for CPU BF16. A 300-step NIS training run with every eligible convolution in this arithmetic tracked BF16 training within noise (`benchmarks/bfp16_training_gate.py`).

## Networks and operations tested

- The 12 models in the table above (`benchmarks/model_zoo.py`): ResNet, VGG, MobileNet, U-Net, Transformer, MLP, LSTM, 1-D conv, conv autoencoder, embedding.
- NIS style transfer and DRIVE segmentation, the two workloads the backend was built for.
- `torch-xdna2-coverage` trains small motifs end to end: MLP, residual CNN, U-Net-like decoder, Transformer, MobileNet-style depthwise, embedding + MLP, and `nis-mini` (the NIS MyNet graph at 72x68). At that size almost all convolutions stay on the CPU, so `nis-mini` checks coverage and correctness, not speed. It also reports which ops fall back to the CPU.
- Correctness scripts in `tests/` check views and storage resizing, deferred writes, weight-cache invalidation, LSTM/GRU gradients including dropout and `create_graph`, and CPU/XDNA loss agreement (see [Tests](#tests)).

Not tested: FP32 or FP16 training, inference-only speed, several processes using the NPU at once, PyTorch versions other than 2.14.

## Install

### 1. System prerequisites

You need:

- a working AMD `amdxdna` kernel driver;
- AMD XRT development headers and runtime (`xrt/xrt_device.h`, `libxrt_coreutil.so`);
- a C++20 compiler.

On the Arch Linux development machine the XRT packages are `xrt` and `xrt-plugin-amdxdna`. The Python package does not install the kernel driver or XRT.

### 2. Install from GitHub

With uv:

```bash
uv pip install "git+https://github.com/mistrjirka/pytorch-XDNA2.git"
```

Install the PyTorch build you want first. To reinstall only this backend and keep your PyTorch build:

```bash
uv pip install --reinstall --no-deps "git+https://github.com/mistrjirka/pytorch-XDNA2.git"
```

Or add it to a uv project with `uv add "git+https://github.com/mistrjirka/pytorch-XDNA2.git"`, or use `pip install` with the same URL.

The `conv3x3w` convolutions need an [mlir-aie / IRON](https://github.com/Xilinx/mlir-aie) Python environment to compile their instruction streams on first use (about 7 s each, cached under `~/.cache/torch-xdna2/`). Point `XDNA_IRON_PYTHON` at it, or put it at `~/mlir-aie-env`. Without it those convolutions stay on the CPU. During the first training run, while streams compile, steps run on the CPU and the autotuner repeats its measurement once the builds finish.

The first import builds a small native bridge against the installed PyTorch and caches it under `~/.cache/torch-xdna2/`. To build and check explicitly:

```bash
python -m xdna_train      # or: torch-xdna2-build
```

If XRT is in a non-standard location, set `XRT_INCLUDE_DIR` and `XRT_LIB_DIR`.

## Quick check

```python
import torch
import xdna_train

print(torch.xdna.is_available())
x = torch.ones(1024, dtype=torch.bfloat16, device="xdna")
print(x.device, x.cpu()[:4])
```

### What `import xdna_train` changes in the process

Importing registers the device, as other out-of-tree PyTorch backends do, so `torch.device("xdna")` works without further calls. If registration fails (no NPU, a missing driver, all hardware contexts in use), the import prints a warning and the rest of PyTorch is unaffected. Outside XDNA tensors the changes are small:

- `Module.to("xdna")`, `.xdna()` and `.to_empty(device="xdna")` keep the module's `Parameter` objects. PyTorch would create new ones for an out-of-tree device, which leaves an optimizer built before the move pointing at the old CPU tensors. Other conversions behave as usual.
- Optimizer hooks act only on XDNA parameters: fused kernels by default, a version bump after fused steps (the NPU weight cache relies on it), and the step autotuner.
- The CPU allocator is wrapped so CPU fallback ops can write their results straight into NPU-visible memory. Other allocations pass through (`XDNA_ADOPT_HOST_OUTPUTS=0` removes the wrapper).
- The backward pass runs on the calling thread for the thread that imported the package.

## How it works

The backend registers PyTorch's `PrivateUse1` device under the name `xdna`. Tensors live in XRT buffer objects mapped into host memory. A coherency tracker records whether the host or the NPU wrote last, because the NPU's DMA is not cache coherent and needs explicit flushes. Ops without an NPU implementation run PyTorch's CPU kernels on the mapped memory without copying.

Supported on the NPU or with a native mapped-memory path:

- bf16 matrix multiply for the three shapes above, forward and both gradients;
- 3x3 convolution forward, input gradient and weight gradient (`conv3x3w`), and the full-frame batch-4 decoder and residual programs used by the DRIVE workload;
- `add.out`, `mul`, `div`, `sqrt`, `addcmul`, `addcdiv`, `lerp`, `sigmoid`, `sub`, `addmm.out` and `bmm.out` on mapped storage, so autograd accumulation and AdamW avoid the generic fallback;
- strided views of non-contiguous tensors, channels-last layout, `as_strided`, `set_`, `resize_` and `out=` with the same checks as the CPU backend.

Details of the `conv3x3w` family:

- One xclbin per family. Instruction streams per (groups, padded width, channel chunks) are compiled on first use in a low-priority background process and cached under `~/.cache/torch-xdna2/<family>/<source hash>/`. Until a stream exists, that convolution runs on the CPU.
- The weight-gradient program is a second xclbin. NPU weight gradients are deferred until their first reader, normally the optimizer step, and run back to back. Weight gradients below 3 GMAC (`XDNA_CONV3X3W_DW_MIN_MACS`) stay on the CPU: below that the program switch costs more than it saves. A deferred weight gradient that is freed unread is dropped.
- `torch.xdna.synchronize()` does not run deferred weight gradients. A benchmark that times `backward()` plus `synchronize()` leaves that work out. Time through `optimizer.step()` or read a gradient with `.cpu()` or `.item()`.
- Convolution outputs are contiguous NCHW. A removed family returned the kernel's native strided layout; CPU BatchNorm on those strides was much slower, and converting once on the producer side took the NIS step from 598 to 510 ms.

Design rules the backend follows, each learned from a measurement:

- Do not promote an NPU primitive from a kernel-only timing; measure the whole training step.
- Do not build im2col matrices.
- Overlap CPU and NPU work only when the memory-bandwidth cost has been measured.
- Do not keep large monotonic buffer arenas just to reduce allocation calls.

See [docs/xdna-device-architecture.md](docs/xdna-device-architecture.md), [docs/fullframe-conv-backward-plan.md](docs/fullframe-conv-backward-plan.md) and [docs/OPTIMIZATION_LOG.md](docs/OPTIMIZATION_LOG.md) (what was tried, with the measurements).

## Environment variables

Nothing needs to be set for normal use. [docs/MODES_AUDIT.md](docs/MODES_AUDIT.md) lists every variable with its default and the evidence behind it. The ones worth knowing:

| Purpose | Variables |
|---|---|
| Choose NPU paths | `XDNA_NPU_MODE=0\|1\|2` (fixes the mode and disables the tuner), `XDNA_AUTOTUNE=0` (no step tuning, all NPU paths), `XDNA_AUTOTUNE_VERBOSE=1` (print the choice), `XDNA_AUTOTUNE_{WARMUP,STEPS,ROUNDS,TOLERANCE}` |
| Switch a feature off for A/B runs | `XDNA_CONV3X3W=0`, `XDNA_CONV3X3W_DW=0`, `XDNA_ENABLE_FAST_FULLFRAME=0`, `XDNA_ENABLE_FAST_CONV11=0`, `XDNA_ENABLE_EXPERIMENTAL_FULLFRAME_CONV=0` (legacy full-frame forward streams only), `XDNA_DISABLE_CPU_DW_OVERLAP=1`, `XDNA_CPU_DW_BATCH_CHUNK=0`, `XDNA_CPU_ISLANDS=0`, `XDNA_FUSED_OPTIMIZER=0`, `XDNA_ZERO_COPY_FALLBACK=0`, `XDNA_ADOPT_HOST_OUTPUTS=0` |
| PyTorch behaviour | `XDNA_AUTOGRAD_THREAD=1` (keep PyTorch's separate autograd device thread) |
| `conv3x3w` build and tuning | `XDNA_IRON_PYTHON` (mlir-aie Python; empty disables on-demand builds), `XDNA_CONV3X3W_SYNC_BUILD=1` (build before the first call), `XDNA_CONV3X3W_{MIN_MACS,DW_MIN_MACS}` (size floors), `XDNA_CONV3X3W_FORCE=1` (bypass the cost model), `XDNA_CONV3X3W_PIECES`, `XDNA_CONV3X3W_WEIGHT_CACHE=0`, cost-model constants `XDNA_CONV3X3W_{NPU_OVERHEAD_MS,NPU_GMACS,HOST_GBS,CPU_GMACS,MARGIN}` |
| Use another build of an artifact | `XDNA_CONV3X3W_DIR`, `XDNA_CONV3X3W_DW_DIR`, `XDNA_FULLFRAME_ARTIFACT_DIR`, `XDNA_FAST_FULLFRAME_ARTIFACT_DIR`, `XDNA_FAST_CONV11_ARTIFACT_DIR` |
| Host resources | `XDNA_BO_CACHE_MB` (cache of freed buffers), `XDNA_HOST_THREADS`, `XDNA_CONV_PACK_THREADS`, `XDNA_CPU_DW_BATCH_CHUNK` (default 1 for batch 4) |
| Diagnostics | `XDNA_CONV3X3W_TRACE=1` (per-convolution trace), `XDNA_PROFILE_MAPPED_CPU=1` (`xdna_train.mapped_cpu_stats()`), `XDNA_PROFILE_FALLBACK=1` (per-op CPU fallback counters) |
| Build and tests | `TORCH_XDNA2_CACHE`, `TORCH_XDNA2_BUILD_VERBOSE=1`, `XRT_INCLUDE_DIR`, `XRT_LIB_DIR`, `XDNA_TRAIN_PHYSICAL=1` (enable the pytest hardware tests) |

Variables of removed experiments are ignored; setting one prints a warning that names it. `docs/MODES_AUDIT.md` lists each removed variable with the measurement behind the removal.

## Limitations

- BF16 training only; FP32 uses CPU paths.
- NPU convolution arithmetic is BFP16 (about 1 percent error, see above).
- The first training run on a machine compiles NPU programs and runs partly on the CPU until they are cached.
- The NPU has a limited number of hardware contexts. A second process using it at the same time can fail to load its programs.
- The device is tied to PyTorch 2.14.x. The native bridge depends on the `PrivateUse1` ABI and is rebuilt for each Python/PyTorch/source combination.
- Linux with the `amdxdna` driver only.

## Compatibility

Tested on Linux with `amdxdna`, a Ryzen AI 9 365 (XDNA2), XRT 2.21.75, PyTorch 2.14.1 and Python 3.12. The package metadata requires `torch>=2.14,<2.15` and Python 3.12 to 3.14; there is no runtime version check, and installing with `--no-deps` bypasses the metadata pin.

## Tests

Before pushing a backend change, run:

```bash
PYTHONPATH=. python tests/quick_check.py     # about 1 minute, needs the NPU
```

It trains a small conv net on CPU and on XDNA from the same seed and compares the loss (this catches NPU convolutions running on stale weights), then runs 16 correctness scripts: views and `as_strided`, GEMM safety, tensor semantics, deferred weight gradients, pending writes, coherency lifetime, `set_` variants, import side effects, LSTM/GRU islands including dropout and higher-order gradients, convolution packing, the weight-gradient floor, the autotuner with pending builds, and runtime hygiene. Run NPU tests one at a time: two processes loading programs can exhaust the hardware contexts.

Hardware scripts for the convolution family: `tests/run_conv3x3w_torch.py` (weight cache under every optimizer), `run_conv3x3w_hw.py`, `run_conv3x3w_dw_hw.py`, `run_conv3x3w_costmodel.py`, `run_conv_output_layout.py`. With pytest installed, `pytest` runs the import-only tests and `XDNA_TRAIN_PHYSICAL=1 pytest` adds the hardware ones.

Benchmarks (all in `benchmarks/`): `model_zoo.py`, `nis_style_transfer.py`, `conv_shape_sweep.py`, `conv_coverage.py`, `bfp16_training_gate.py`. Run them on AC power and compare CPU and XDNA in alternating order (ABBA), because the first run of a pair sees a cooler chip.

The training coverage suite:

```bash
torch-xdna2-coverage --motif all --steps 2 --threads 8
torch-xdna2-coverage --motif nis-mini --steps 5 --threads 16
torch-xdna2-coverage --motif transformer --json
```

Use it as an admission test: a change should improve its target motif and not regress the others.

## Development

```bash
uv build                         # build a wheel
uv pip install --no-deps .       # install a local checkout
python -m xdna_train             # hardware check
```

## License

Project code is MIT licensed. Bundled and generated third-party components keep their own licenses; see `THIRD_PARTY_NOTICES.md` and `LICENSES/`.
