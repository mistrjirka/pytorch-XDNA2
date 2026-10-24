#!/usr/bin/env python3
"""The step autotuner re-judges CPU-placed conv shapes on whole-step time.

Pure Python (simulated clock, no NPU work).  Shape A is faster per call on
the CPU but its NPU consumers then pack it: the step is faster with A on the
NPU, so A must end there.  Shape B costs the step more on the NPU and must
go back to the CPU.  A shape the per-call timing put on the NPU is not
touched.
"""
import sys
import time
import types

from xdna_train import device

A, B, N = (64, 3, 64, 64, 64, 1, 3), (64, 64, 4, 64, 64, 1, 1), (64, 64, 64, 64, 64, 1, 3)
state = {"mode": 2, "clock": 0.0, "npu": {A: False, B: False, N: True}, "sets": []}


def step_ms():
    base = {2: 100.0, 1: 180.0, 0: 250.0}[state["mode"]]
    return base - (5.0 if state["npu"][A] else 0.0) + (5.0 if state["npu"][B] else 0.0)


def set_placement(key, npu):
    state["npu"][tuple(key)] = npu
    state["sets"].append(tuple(key))


fake_c = types.SimpleNamespace(
    iron_builds_pending=lambda: 0,
    set_npu_mode=lambda m: state.update(mode=m),
    conv_placements=lambda: [{"key": k, "npu": v} for k, v in state["npu"].items()],
    set_conv_placement_of=set_placement,
)
real_c, real_clock = device._C, time.perf_counter
device._C = fake_c
time.perf_counter = lambda: state["clock"]
try:
    tuner = device._StepAutotuner(warmup=3, steps=2, rounds=1, tolerance=0.03)
    param = types.SimpleNamespace(device=types.SimpleNamespace(type="xdna"))
    opt = types.SimpleNamespace(param_groups=[{"params": [param]}])
    for _ in range(200):
        state["clock"] += step_ms() / 1e3
        tuner(opt, (), {})
        if tuner.result is not None:
            break
finally:
    device._C, time.perf_counter = real_c, real_clock

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


r = tuner.result
check("tuner finished", r is not None and not tuner.active)
check("mode 2 kept", r is not None and r["mode"] == 2)
check("shape that speeds the step up moves to the NPU", state["npu"][A], str(r and r["placements"]))
check("shape that slows the step down goes back to the CPU", not state["npu"][B])
check("NPU shape untouched", N not in state["sets"] and state["npu"][N])
if failures:
    print("FAILED:", failures)
    sys.exit(1)
print("ALL OK")
