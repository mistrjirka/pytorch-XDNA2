"""pytest plugin for running PyTorch's upstream test suites on the xdna device.

    python -m pytest -p xdna_pytest_plugin test/test_ops.py ...

* imports xdna_train first, so PyTorch's device-generic test machinery creates a
  PrivateUse1 test base for the device (also inside xdist workers);
* reclassifies failures that are understood and accepted according to
  known_deviations.json (reported as xfail with the rule code in the reason);
* with XDNA_STATS_FILE set, appends the ops that fell back to the CPU / ran in
  mapped-CPU handlers / ran on the NPU per test as JSON lines.
"""
import json
import os

import pytest

import xdna_train
from deviations import classify

_STATS = os.environ.get("XDNA_STATS_FILE")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != "call" or not rep.failed:
        return
    message = str(rep.longrepr)
    rule = classify(item.name, message)
    if rule is not None:
        rep.outcome = "skipped"
        rep.wasxfail = f"known deviation [{rule['code']}]: {rule['why']}"


def pytest_runtest_setup(item):
    if _STATS:
        xdna_train.reset_fallback_stats()
        xdna_train.reset_mapped_cpu_stats()


def pytest_runtest_teardown(item, nextitem):
    if not _STATS:
        return
    fallback, mapped = xdna_train.fallback_stats(), xdna_train.mapped_cpu_stats()
    if fallback or mapped:
        with open(_STATS, "a") as f:
            f.write(json.dumps({"test": item.nodeid, "fallback": fallback, "mapped": mapped}) + "\n")
