"""Build the host-only coefficient-slot probe before hardware verification."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from xdna_tools.diagnostics import find_xrt_paths

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
compiler = shutil.which(os.environ.get("CXX", "c++"))
include, library = find_xrt_paths()
if compiler is None or include is None or library is None:
    raise SystemExit("C++ compiler and XRT development files are required")
command = [compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
           "-I", str(root / "xdna_train/_vendor/xrt_shim"), "-I", str(include),
           str(root / "tests/sum_buffer_hw.cpp"), str(root / "xdna_train/_native/train_xrt_shim.cpp"),
           "-L" + str(library), "-lxrt_coreutil", "-Wl,-rpath," + str(library), "-o", str(args.output)]
subprocess.run(command, check=True)
print(args.output)
