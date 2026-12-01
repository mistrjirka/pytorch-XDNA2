# Verification

During main step 7, run only checks for changed behavior. Reserve full acceptance
and gate-wide cache preparation for the end of that step. A finished helper,
sub-batch or commit does not trigger full acceptance.

## Focused development

Batch implementation before checking it. Select the existing contract or hardware
case that can detect the change's failure. Do not run the smoke test as an extra
layer after every focused test.

```bash
PYTHONPATH=. python tests/quick_check.py --case test_row_input_projection.py
PYTHONPATH=. python tests/quick_check.py --case run_row_inputs_hw.py -- --case written_view
```

Repeat `--case` for multiple scripts without script arguments. Arguments after
`--` require exactly one script. `--case training` selects the existing CPU/NPU
training check alone. `--list` lists selected cases without importing Torch,
compiling native code or starting a test.

The focused and smoke modes have a 300-second total budget. This includes an
explicit native build. `--timeout` may raise it to at most 600 seconds. A timeout,
failed case or interruption stops the run. The runner terminates its owned child
process group and starts no further case. It does not retry or broaden coverage.

Targets, including preparation:

- Planner or metadata: under two minutes, using affected pure contracts and saved graphs.
- Runtime binding or ownership: under five minutes, using the affected contract and a small hardware case.
- Kernel or DMA: estimate the required image builds and numerical cases first.
- More than ten minutes: explain the specific risk and cost, and agree on the exception before starting.

Docs, comments and test registration alone need no execution.

## Compilation and hardware

A native-only change needs no NPU-program rebuild. After a native implementation
batch, build once in performance mode before hardware execution:

```bash
PYTHONPATH=. python tests/quick_check.py --build-native --case run_row_inputs_hw.py -- --case written_view
```

The runner restores power-saver before the case and again on exit. Without
`--build-native`, it leaves the power profile unchanged. Prepare matching native
code before hardware tests, so a test import does not compile in power-saver.

For a kernel change, prepare only the focused case's real image requests and stream
keys in performance mode. Use its existing `--prepare-only` entry when available.
Run hardware tests serially in power-saver. The runner never prebuilds program
caches. Missing program caches can still trigger the backend's existing on-demand
compiler, so preparation belongs in the same announced time budget.

## Smoke check

```bash
PYTHONPATH=. python tests/quick_check.py
```

The default runs the existing CPU/NPU training oracle plus view, GEMM and import
safety. The training length, numerical bounds and actual-NPU assertions are
unchanged. This is not the full regression or evidence that step 7 is complete.
The parent process imports no backend and holds no NPU context while children run.

## Final acceptance

The original full regression list remains available explicitly:

```bash
PYTHONPATH=. python tests/quick_check.py --full
```

This runs the full former `quick_check` list, not the complete model/hardware gate.
The local full regression script calls it with `--full`, preserving that coverage.
Do not run it during ordinary step-7 development. Full mode has no default time
budget, but accepts `--timeout` when a limit is needed.

The durable local acceptance entry points require `--step-7-complete` before any
build or test work:

```bash
bash ~/.cache/torch-xdna2/gates/tools/verify_gate.sh --step-7-complete NAME BASELINE_COMMIT
bash ~/.cache/torch-xdna2/gates/tools/verify_gate_resume.sh --step-7-complete NAME BASELINE_COMMIT
```

Gate-wide `prebuild_used.sh` requires the same leading flag. These entry points
remain local tooling, not packaged project commands. The flag makes the verification phase
boundary explicit. It is not permission to claim unfinished work is complete.
Stopped older wrappers omit the flag and cannot silently restart a broad run.

Before final acceptance, close the step-7 crossing checklist across the model zoo
and labs, and identify allowed external-input, host-output and scalar boundaries.
Preserve forward, dX, batched dW and optimizer checks. Keep numerical bounds strict.
No performance verdict precedes residency.

Cost acceptance (added 2026-11-21) is structural, not a speed verdict:

- A host-only scaling test lowers every executor at two shapes that differ 4×
  in elements. Actions, submissions and instruction bytes must stay constant or
  grow only by documented DMA hardware split limits.
- Every zoo receipt records the steady-step wall time next to the CPU baseline,
  plus per-executor action and submission counts and peak RSS.
- No executor is accepted at small fixture shapes only. Exercise the real zoo
  shapes as well.
- Speed (user intent, 2026-11-21: "faster and more efficient than CPU"):
  each zoo model's steady NPU step must be faster than its CPU baseline
  (same model, BF16, same machine, ABBA in power-saver). Host CPU time per
  step is reported. This supersedes the archived rule against promising a
  speed target before composition, for final acceptance.

See `.pi/plans/main7-streaming-execution/plan.md`.

## Retained evidence

Every runner invocation creates a new durable directory under
`~/.cache/torch-xdna2/gates/focused`, or a new directory named by `--log-dir`.
Each child has a complete log. `result.json` records selection, commands, elapsed
time, return codes and completion. Existing directories are not overwritten.
A successful focused receipt is not a full-gate pass or an automatic cache key.

Retain completed checks whose relevant inputs still match. Rerun only failed,
new or invalidated cases. In particular, a fixture-only correction does not
invalidate an unchanged kernel image. Never treat an interrupted build as verified
or mix streams with a different source, toolchain or static program ABI.

Dependency-specific kernel/image caching and full-suite duplicate removal are
separate follow-ups. This runner change does not weaken source identities or
remove regression coverage.
