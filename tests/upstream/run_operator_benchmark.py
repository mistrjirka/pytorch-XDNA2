#!/usr/bin/env python3
"""Run PyTorch's own benchmarks/operator_benchmark on the xdna device.

The suite hard-codes device lists such as ["cpu", "cuda"] and a fixed set of valid
device names.  This launcher edits none of its files; before the suite's test
modules are imported it

* allows "xdna" as a device name,
* maps the "cuda" entries of every config to "xdna" (cpu entries stay, so each
  test definition yields a cpu and an xdna case that can be compared),
* forces the accelerator-style synchronisation after every timed batch (NPU work
  is queued; unsynchronised timings would be wrong),
* switches on the per-op CPU-fallback / NPU counters and prints them at the end.

    python tests/upstream/run_operator_benchmark.py pt.mm_test --device xdna --tag-filter short \\
        --min-time-per-test 0.05

``--src`` (default ~/.cache/torch-xdna2/upstream) is where ``run_suite.py fetch``
put the PyTorch sources.  Remaining arguments go to the suite's own runner
(``--list-tests``, ``--operators``, ``--forward-only``, ``--output-csv`` ...).
"""
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")
os.environ.setdefault("XDNA_PROFILE_FALLBACK", "1")

src = Path(os.environ.get("XDNA_UPSTREAM_DIR", Path.home() / ".cache" / "torch-xdna2" / "upstream"))
args = sys.argv[1:]
if args[:1] == ["--src"]:
    src, args = Path(args[1]), args[2:]
module, args = args[0], args[1:]
suite = src / "pytorch" / "benchmarks" / "operator_benchmark"
sys.path.insert(0, str(suite))
os.chdir(suite)
sys.argv = [sys.argv[0]] + args

import torch  # noqa: E402
import xdna_train  # noqa: E402

torch.accelerator.synchronize = torch.xdna.synchronize

import benchmark_utils  # noqa: E402
import operator_benchmark as op_bench  # noqa: E402
import benchmark_pytorch  # noqa: E402

benchmark_utils._supported_devices.add("xdna")


def _xdna_for_cuda(fn):
    def wrapper(*a, **kw):
        def fix(cfg):
            if isinstance(cfg, dict):
                cfg = dict(cfg)
                if "device" in cfg:
                    cfg["device"] = [("xdna" if d == "cuda" else d) for d in cfg["device"]]
                if "cross_product_configs" in cfg:
                    cfg["cross_product_configs"] = fix(cfg["cross_product_configs"])
            return cfg
        return fn(*a, **fix(kw))
    return wrapper


for name in ("config_list", "cross_product_configs"):
    for mod in (op_bench, benchmark_utils):
        setattr(mod, name, _xdna_for_cuda(getattr(mod, name)))

case = benchmark_pytorch.PyTorchOperatorTestCase
_forward, _backward = case.run_forward, case.run_backward
case.run_forward = lambda self, n, p, sync: _forward(self, n, p, True)
case.run_backward = lambda self, n, p=False, sync=False: _backward(self, n, p, True)

importlib.import_module(module)
try:
    op_bench.benchmark_runner.main()
finally:
    fallback, mapped = xdna_train.fallback_stats(), xdna_train.mapped_cpu_stats()
    print("\n# xdna ops that ran as generic CPU fallback (calls, total ms):")
    for k, v in sorted(fallback.items(), key=lambda kv: -kv[1]["total_ms"])[:25]:
        print(f"#   {k:40s} {int(v['calls']):8d} {v['total_ms']:10.1f}")
    print("# xdna ops handled in mapped-CPU handlers / NPU kernels (calls, total ms):")
    for k, v in sorted(mapped.items(), key=lambda kv: -kv[1]["total_ms"])[:25]:
        print(f"#   {k:40s} {int(v['calls']):8d} {v['total_ms']:10.1f}")
