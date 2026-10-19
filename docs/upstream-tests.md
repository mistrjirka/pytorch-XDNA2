# Running PyTorch's own test and benchmark suites

[Back to the README](../README.md)

The backend is checked against PyTorch's upstream suites, unmodified, instead of
hand-written re-implementations. None of them ships in the PyTorch wheel; the
tooling in `tests/upstream/` fetches the sources that match the installed
PyTorch tag and runs them on the `xdna` device.

| Suite | What it answers | How it runs here |
|---|---|---|
| OpInfo: `test/test_ops.py`, `test_ops_gradients.py`, `test_ops_fwd_gradients.py` | Does an operator behave correctly across input cases, layouts, dtypes and gradients? | `tests/upstream/run_suite.py` (pytest, PrivateUse1 test base) |
| `benchmarks/operator_benchmark` | How fast are individual operators and backward paths across sizes? | `tests/upstream/run_operator_benchmark.py` |
| TorchBench (`pytorch/benchmark`) | How does the backend perform on complete models? | `tests/upstream/run_torchbench.py` |

## Setup

```bash
pip install pytest pytest-timeout pytest-reportlog expecttest hypothesis scipy
python tests/upstream/run_suite.py fetch          # sparse clone of the matching torch tag + TorchBench
```

`fetch` writes to `~/.cache/torch-xdna2/upstream` (override with `XDNA_UPSTREAM_DIR`
or `--src`).

## OpInfo and gradient suites

```bash
python tests/upstream/run_suite.py collect test_ops.py test_ops_gradients.py test_ops_fwd_gradients.py --out ids.txt
python tests/upstream/run_suite.py run --ids ids.txt --out results.jsonl --jobs 2
python tests/upstream/run_suite.py summary results.jsonl      # exit status 1 if anything unexplained fails
python tests/upstream/run_suite.py twins results.jsonl --out twins.jsonl
```

* PyTorch's device-generic machinery instantiates the `...PRIVATEUSE1` / `...XDNA`
  classes (the device is registered as the PrivateUse1 backend). Every OpInfo
  test runs for every supported dtype: forward, `out=`, in-place and method
  variants, non-contiguous inputs, memory overlap, error inputs, backward,
  double backward, forward-mode AD, math-bit (`conj`/`neg`) views, FakeTensor
  cross-references and the Python reference implementations.
* `run` isolates every chunk of ids in its own process (one test file per
  process) and resumes; a crash or hang is recorded for that test only.
* **Use at most 2 jobs and nothing else on the NPU.** Every process opens the
  NPU. Four parallel jobs exhausted the hardware contexts
  (`DRM_IOCTL_AMDXDNA_CREATE_HWCTX ... -22`) and the NPU firmware stopped
  responding (`aie2_suspend_fw failed`, `smu cmd 4 failed`), which only
  `sudo modprobe -r amdxdna && sudo modprobe amdxdna` or a reboot clears. A
  family that cannot be opened now only warns and the operation uses the CPU
  kernel, but a dead firmware cannot be worked around.
* The OpInfo tests use small shapes, so they exercise the *semantics* of the
  XDNA tensors and the CPU-kernel paths over mapped memory, not the NPU kernels
  (those are covered by `tests/run_*.py` and `tests/quick_check.py`).

### Known deviations

`tests/upstream/known_deviations.json` lists failures that are understood and
accepted; a failing test that matches a rule is reported as a known deviation
with the rule's code, everything else is a failure. `twins` runs the CPU twin
of each failing test: XDNA executes the CPU kernels, so a failure the CPU
shares or that OpInfo already marks as an expected failure for `device_type='cpu'`
is not a defect of the device.

RESULTS_PLACEHOLDER

## Operator benchmarks

```bash
python tests/upstream/run_operator_benchmark.py pt.mm_test --device xdna --tag-filter short --min-time-per-test 0.05
python tests/upstream/run_operator_benchmark.py pt.conv_test --device cpu  --tag-filter short --min-time-per-test 0.05
```

The suite hard-codes `["cpu", "cuda"]` device lists. The launcher maps `cuda` to
`xdna`, allows the name, synchronises the device after each timed batch and
prints which operators ran as generic CPU fallback (`xdna_train.fallback_stats()`),
in mapped-CPU handlers, or on the NPU (`mapped_cpu_stats()`). No file of the
suite is edited.

## TorchBench

```bash
python tests/upstream/run_torchbench.py --models resnet18,mobilenet_v2,alexnet --device xdna --bf16 --budget 15
python tests/upstream/run_torchbench.py --models resnet18,mobilenet_v2,alexnet --device cpu  --bf16 --budget 15
```

TorchBench's own `run.py` accepts only `cpu` and `cuda`; the driver uses the
suite's model loader and each model's `invoke()` (one eval forward, or one
train step with the model's own optimizer and loss) and prints one JSON line per
model and test. Each model's own dependencies (torchvision, timm,
transformers, ...) must be installed.
