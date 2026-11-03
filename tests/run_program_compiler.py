"""Run the native compiler service on real warm, missing-stream and cold jobs."""
import json
from pathlib import Path
import sys

from xdna_train import device, planner_catalogue
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS
from xdna_train._designs.program_catalogue import DwRequest, ProgramRequest
from xdna_tools.design_sources import program_source_identity

C = device._C
repo = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1])
cold = Path(sys.argv[2])
source = program_source_identity(repo / "xdna_train/_designs")
location = Path((root / "program-location.txt").read_text())
assert location.parent.name == source
command = [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", sys.argv[3],
           str(repo / "xdna_train/_designs/program_streams.py")]
fields = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
streams = [
    {"family": "conv3x3w", "key": "g1_w18_c2_i128", "arguments": "--groups 1 --wp 18 --chunks 2 --in-cin 128", "selectors": fields},
    {"family": "conv3x3w_dw", "key": "dw:g1_w18_c2_d2_p0_q0_xr128_dr128_g",
     "arguments": "--groups 1 --wp 18 --chunks 2 --cochunks 2 --ci-pass 0 --co-pass 0 --x-rs 128 --d-rs 128 --g-state 1", "selectors": {}},
    {"family": "adam", "key": "adam:n160_i128_o128_f21_d21",
     "arguments": "--chunks 160 --cin 128 --cout 128 --f-obs 21 --d-obs 21", "selectors": {}},
]
C.configure_program_compiler(str(root), source, command)
logs = lambda: set((root / source).glob("build-*.log"))
before = logs()
ready = C.compile_program_streams(streams)
assert ready["status"] == "ready" and not ready["boundaries"] and len(ready["images"]) == 1
assert logs() == before, "warm streams unnecessarily entered the compiler"
# A different shape uses the same measured program. Only its stream is absent.
extra = {**streams[0], "key": "g2_w18_c2_i128", "arguments": "--groups 2 --wp 18 --chunks 2 --in-cin 128"}
missing = not (location / (extra["key"] + ".bin")).exists()
expanded = C.compile_program_streams([*streams, extra])
assert expanded["status"] == "ready" and not expanded["boundaries"]
assert (location / (extra["key"] + ".bin")).is_file()
assert expanded["images"] == ready["images"]
assert len(logs() - before) == int(missing)
C.compile_program_streams([*streams, extra])
assert len(logs() - before) == int(missing)
print("REAL NATIVE WORKER WARM REUSE AND FINAL-ABI STREAM LOWERING OK", flush=True)

# One deliberately cold, small dW image proves the queue can bootstrap a real
# image. This check compiles only. It does not create an NPU hardware context.
C.configure_program_compiler(str(cold), source, command)
request = ProgramRequest((DwRequest(),))
result = C.compile_program_streams([streams[1]])
assert result["status"] == "ready" and not result["boundaries"]
assert len(result["images"]) == 1 and result["images"][0]["request_identity"] == request.identity
path = cold / source / request.identity
assert (path / "dw_g1_w18_c2_d2_p0_q0_xr128_dr128_g.bin").is_file()
assert json.loads((path / "program.resources.json").read_text())["source_identity"] == source
cold_logs = list((cold / source).glob("build-*.log"))
assert len(cold_logs) == 2, "cold stream must prepare an image, then lower its stream"
cold_results = [json.loads(path.read_text().splitlines()[-1]) for path in cold_logs]
assert sum("key" not in result for result in cold_results) == 1
assert sum("key" in result for result in cold_results) == 1
warm = set((cold / source).glob("build-*.log"))
assert C.compile_program_streams([streams[1]]) == result
assert set((cold / source).glob("build-*.log")) == warm
print("REAL NATIVE WORKER IMAGE-FIRST BOOTSTRAP AND LATER CHECKED STREAM OK", flush=True)

# Requirement-only preparation must not invent a key or complete a later stream.
images = cold.with_name(cold.name + "_images")
assert not images.exists(), images
requirements = [planner_catalogue.program_requirement(request.to_dict())]
C.configure_program_compiler(str(images), source, command)
result = C.compile_program_images(requirements)
assert result["status"] == "ready" and not result["boundaries"]
image_path = images / source / request.identity
assert (image_path / "program.xclbin").is_file() and list(image_path.glob("*.bin")) == []
image_logs = set((images / source).glob("build-*.log"))
assert len(image_logs) == 1
assert C.compile_program_images(requirements) == result
assert set((images / source).glob("build-*.log")) == image_logs
lowered = C.compile_program_streams([streams[1]])
assert lowered["images"] == result["images"] and (image_path / "dw_g1_w18_c2_d2_p0_q0_xr128_dr128_g.bin").is_file()
assert len(set((images / source).glob("build-*.log")) - image_logs) == 1
before = set((images / source).glob("build-*.log"))
for bad in [{"profile": "foreign", "capabilities": ["dw"]},
            {"profile": requirements[0]["profile"], "capabilities": ["dw", "dw"]},
            {"profile": requirements[0]["profile"], "capabilities": [1]},
            {**requirements[0], "key": "fake"}]:
    try:
        C.compile_program_images([bad])
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("native image boundary accepted malformed requirements")
assert set((images / source).glob("build-*.log")) == before
print("REAL NATIVE REQUEST-ONLY IMAGE -> LATER REAL STREAM AT SAME ABI OK", flush=True)
