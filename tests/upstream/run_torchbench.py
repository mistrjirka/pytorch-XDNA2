#!/usr/bin/env python3
"""Run models of TorchBench (github.com/pytorch/benchmark) on the cpu or xdna device.

TorchBench's own ``run.py`` only accepts ``cpu`` and ``cuda``; this driver uses the
suite's model loader (``torchbenchmark.load_model_by_name``) and each model's own
``BenchmarkModel.invoke()`` (one eval forward, or one train step with the model's
optimizer and loss), so the workloads are TorchBench's, unchanged.  One JSON line per
(model, test) with the median iteration time and, on xdna, the ops that ran as CPU
fallback or in mapped-CPU handlers.

    python tests/upstream/run_torchbench.py --models resnet18,mobilenet_v2 --device xdna
    python tests/upstream/run_torchbench.py --models resnet18 --device cpu --bf16

Each model's own dependencies (torchvision, timm, transformers, ...) must be
installed; models that need datasets or extra packages report an error line.
``run_suite.py fetch`` clones TorchBench into the ``--src`` directory.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True, help="comma separated TorchBench model names")
ap.add_argument("--device", default="xdna")
ap.add_argument("--tests", default="eval,train")
ap.add_argument("--budget", type=float, default=15.0, help="seconds of timed iterations per test")
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--bf16", action="store_true", help="run under bf16 autocast (the training dtype of this backend)")
ap.add_argument("--batch-size", type=int, default=None)
ap.add_argument("--src", default=os.environ.get("XDNA_UPSTREAM_DIR", str(Path.home() / ".cache/torch-xdna2/upstream")))
args = ap.parse_args()

sys.path.insert(0, str(Path(args.src) / "torchbench"))
if args.device == "xdna":
    os.environ.setdefault("XDNA_PROFILE_FALLBACK", "1")
    os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")
    import xdna_train
import torch
from torchbenchmark import load_model_by_name


def sync():
    if args.device == "xdna":
        torch.xdna.synchronize()


def top(stats, n, k=8):
    rows = [(name, round(v["total_ms"] / n, 2), int(v["calls"] / n)) for name, v in stats.items()]
    return sorted(rows, key=lambda r: -r[1])[:k]


for name in args.models.split(","):
    for test in args.tests.split(","):
        rec = {"model": name, "test": test, "device": args.device, "bf16": args.bf16}
        try:
            model = load_model_by_name(name)(test=test, device=args.device, batch_size=args.batch_size)
            rec["batch_size"] = model.batch_size

            def once():
                if args.bf16:
                    with torch.autocast(args.device, dtype=torch.bfloat16):
                        model.invoke()
                else:
                    model.invoke()
                sync()

            t0 = time.perf_counter()
            for _ in range(args.warmup):
                once()
            rec["warmup_s"] = round(time.perf_counter() - t0, 2)
            if args.device == "xdna":
                xdna_train.reset_fallback_stats()
                xdna_train.reset_mapped_cpu_stats()
            times = []
            end = time.perf_counter() + args.budget
            while (time.perf_counter() < end or len(times) < 3) and len(times) < 200:
                t = time.perf_counter()
                once()
                times.append((time.perf_counter() - t) * 1e3)
            times.sort()
            rec.update(status="ok", iters=len(times), median_ms=round(times[len(times) // 2], 2),
                       min_ms=round(times[0], 2))
            if args.device == "xdna":
                fallback, mapped = xdna_train.fallback_stats(), xdna_train.mapped_cpu_stats()
                rec["fallback_ms_per_iter"] = round(sum(v["total_ms"] for v in fallback.values()) / len(times), 2)
                rec["fallback_top"] = top(fallback, len(times))
                rec["mapped_top"] = top(mapped, len(times), 10)
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # a model that cannot run is a result, not a crash of the driver
            rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}", tb=traceback.format_exc()[-600:])
        print(json.dumps(rec), flush=True)
