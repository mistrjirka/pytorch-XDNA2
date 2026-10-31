"""Build window engine streams on the shared profile for hardware comparison.

usage: build_window_shared_hw.py OUT [conv3x3w stream arguments]
"""
import argparse
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
import conv3x3w as cw
from window_shared import build_shared_window

ap = argparse.ArgumentParser()
ap.add_argument("output", type=Path)
for name, parameter in inspect.signature(cw.stream_schedule).parameters.items():
    ap.add_argument("--" + name.replace("_", "-"), type=type(parameter.default), default=parameter.default)
args = ap.parse_args()
stream = {name: getattr(args, name) for name in inspect.signature(cw.stream_schedule).parameters}
build_shared_window(args.output, **stream)
print("WINDOW SHARED IMAGE BUILT", flush=True)
