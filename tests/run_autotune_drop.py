#!/usr/bin/env python3
"""The step autotuner drops a mode that clearly loses, but measures close calls fully.

Pure Python (simulated clock, no NPU work).  lab04-like costs (modes 1 and 0
at 1.7x and 2.4x of mode 2) must end tuning after one timed step of each slow
mode.  UNet-like costs (the docstring case: 67 / 50 / 56 ms, a 1.34x spread)
must still run the full ABBA schedule and pick mode 1.
"""
import sys
import time
import types

from xdna_train import device


def tune(cost):
    """Steps until the tuner decides, the chosen mode, and slow steps taken."""
    state = {"mode": 2, "clock": 0.0}
    fake_c = types.SimpleNamespace(iron_builds_pending=lambda: 0,
                                   set_npu_mode=lambda m: state.update(mode=m),
                                   conv_placements=lambda: [])
    real_c, real_clock = device._C, time.perf_counter
    device._C = fake_c
    time.perf_counter = lambda: state["clock"]
    try:
        tuner = device._StepAutotuner(warmup=3, steps=2, rounds=1, tolerance=0.03)
        param = types.SimpleNamespace(device=types.SimpleNamespace(type="xdna"))
        opt = types.SimpleNamespace(param_groups=[{"params": [param]}])
        modes = []
        for step in range(1, 100):
            modes.append(state["mode"])
            state["clock"] += cost[state["mode"]] / 1e3
            tuner(opt, (), {})
            if tuner.result is not None:
                return step, tuner.result["mode"], sum(m != tuner.result["mode"] for m in modes)
    finally:
        device._C, time.perf_counter = real_c, real_clock
    return None, None, None


failures = []


def check(name, ok, detail):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}")
    if not ok:
        failures.append(name)


steps, mode, slow = tune({2: 530.0, 1: 900.0, 0: 1270.0})
check("clear losers are dropped early", mode == 2 and slow <= 4, f"mode {mode}, decided at step {steps}, {slow} slow steps")
steps, mode, slow = tune({2: 67.0, 1: 50.0, 0: 56.0})
check("close call keeps the full schedule", mode == 1 and steps >= 3 + 6 * 3, f"mode {mode}, decided at step {steps}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
