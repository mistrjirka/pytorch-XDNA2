"""Read actual compiler outcomes through the native loader, with no NPU context."""
import json
from pathlib import Path
import sys

from xdna_train import device, planner_catalogue
from xdna_train._designs.program_catalogue import ProgramRequest

for folder in sys.argv[1:]:
    root = Path(folder)
    files = sorted(root.glob("*/*/program.outcome"))
    assert files, root
    for path in files:
        directory, source = path.parent, path.parent.parent.name
        report = directory / ("program.resources.json" if (directory / "program.xclbin").exists() else "program.conflict.json")
        data = json.loads(report.read_text())
        request = ProgramRequest.from_dict(data["stream_contract"]["request"])
        canonical = json.dumps(request.to_dict(), sort_keys=True, separators=(",", ":"))
        candidate = planner_catalogue.load_program_candidate(root, source, request.to_dict())
        actual = device._C.read_program_outcome(str(path), source, request.identity, canonical)
        if actual["status"] == "verified":
            assert candidate["outcome"] == {"status": "verified"}
            assert actual["static_identity"] == data["static_identity"] and actual["stack_budget"] == data["stack_budget"]
        else:
            assert actual == candidate["outcome"], (actual, candidate)
        for expected_source, expected_request in (("0" * 16 if source != "0" * 16 else "1" * 16, canonical),
                                                   (source, canonical + " ")):
            try:
                device._C.read_program_outcome(str(path), expected_source, request.identity, expected_request)
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError("native loader accepted foreign source or request")
        print(directory.name, actual, flush=True)
print("REAL COMPILER OUTCOME -> NATIVE CACHE LOADER OK", flush=True)
