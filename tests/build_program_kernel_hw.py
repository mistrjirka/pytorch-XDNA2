"""Lower one DMA-only stream against an already checked generic image."""
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "xdna_train/_designs")]
from program_catalogue import ProgramRequest
from xdna_tools.diagnostics import find_xrt_paths
from program_streams import build_catalogue_stream, create_program_stream

image = Path(sys.argv[1])
output = Path(sys.argv[2])
report = json.loads((image / "program.resources.json").read_text())
request = ProgramRequest.from_dict(report["stream_contract"]["request"])
options = dict(groups=8, wp=4, chunks=2, in_cin=128, out_rs=512, fold=2)
stream = create_program_stream(request, "conv3x3w", options)
directory, key, placement = build_catalogue_stream(image.parent.parent, request, "conv3x3w", options)
assert directory == image and placement.identity == report["static_identity"]
# This DMA-only fold moves bf16 X/Y. It does not bind packed weights or
# epilogue input, whose compiler types need not be NumPy scalar dtypes.
sizes = [16] * 5
for index in (0, 2):
    sizes[index] = int(stream.argument_types[index].__args__[0][0]) * 2
# Region one of argument four uses a physical 128-byte completion BO.
sizes[4] = 128
sizes[2] = max(sizes[2], (8 * 9 + 8) * 512 * 2)
include, library = find_xrt_paths()
compiler = shutil.which(os.environ.get("CXX", "c++"))
if include is None or library is None or compiler is None:
    raise RuntimeError("XRT development files and C++ compiler are required")
binary = output.with_suffix(".probe")
command = [compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
           "-I", str(root / "xdna_train/_vendor/xrt_shim"), "-I", str(include),
           str(root / "tests/program_kernel_hw.cpp"), str(root / "xdna_train/_native/train_xrt_shim.cpp"),
           "-L" + str(library), "-lxrt_coreutil", "-Wl,-rpath," + str(library), "-o", str(binary)]
built = subprocess.run(command, capture_output=True, text=True)
if built.returncode:
    raise RuntimeError(built.stderr)
output.write_text(json.dumps({"image": str(image / "program.xclbin"), "stream": str(image / (key + ".bin")),
                              "source": report["source_identity"], "request": request.identity,
                              "abi": placement.identity, "bytes": sizes, "probe": str(binary)}, indent=2))
print("CHECKED DMA STREAM FOR CONTEXT-LIFETIME PROBE", key, flush=True)
