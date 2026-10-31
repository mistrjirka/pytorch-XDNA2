"""Check the native chooser through catalogue requests, without NPU execution."""
import copy
from unittest.mock import patch
import xdna_train
from xdna_train import device, planner_catalogue

C = device._C
profile = planner_catalogue.catalogue()["programs"]["profile"]


def request(*engines):
    return {"schema": 1, "target": "npu2", "profile": profile, "engines": list(engines)}


def candidate(identity, value, status="verified", **conflict):
    return dict(identity=identity, **planner_catalogue.program_requirement(value), outcome=dict(status=status, **conflict))


window = {"engine": "window", "engines": ["conv"], "fragments": []}
dw, state = {"engine": "dw"}, {"engine": "state"}
stages = [dict(planner_catalogue.program_requirement(request(engine)), cut_before=True) for engine in (window, dw, state)]
images = [candidate("all", request(window, dw, state), "unbuilt"), candidate("window", request(window)),
          candidate("update", request(dw, state))]
assert C.choose_programs(stages, images) == {"status": "needs_build", "programs": ["all"]}
images[0]["outcome"] = {"status": "conflict", "resource": "code", "required": 18048, "capacity": 16384}
result = C.choose_programs(stages, images)
assert result["programs"] == ["window", "update", "update"], result
assert [b["stage"] for b in result["boundaries"]] == [0, 1], result
assert all(b["resource"] == "code" and b["required"] == 18048 for b in result["boundaries"]), result
assert C.choose_programs(stages, images[1:])["status"] == "needs_composition"
images[0]["outcome"] = {"status": "verified"}
assert C.choose_programs(stages, images) == {"status": "ready", "programs": ["all"] * 3, "boundaries": []}
for bad in ({"status": "conflict", "resource": "compiler_error", "required": 18048, "capacity": 16384},
            {"status": "conflict", "resource": "code", "required": True, "capacity": 16384},
            {"status": "conflict", "resource": "code", "required": 1, "capacity": 16384}, {"status": "unknown"}):
    changed = copy.deepcopy(images)
    changed[0]["outcome"] = bad
    try:
        C.choose_programs(stages, changed)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError(bad)
print("NATIVE PROGRAM PARTITION OK")

# Optional real compiler artifacts. These checks do not load their kernels.
import json
from pathlib import Path
import sys

if len(sys.argv) > 1:
    root = Path(sys.argv[1])
    directory = Path((root / "program-location.txt").read_text())
    data = json.loads((directory / "program.resources.json").read_text())
    value = data["stream_contract"]["request"]
    real = planner_catalogue.load_program_candidate(root, directory.parent.name, value)
    assert real["outcome"]["status"] == "verified", real
    real_stages = [dict(planner_catalogue.program_requirement({**value, "engines": [engine]}), cut_before=True)
                   for engine in value["engines"]]
    chosen = C.choose_programs(real_stages, [real])
    assert chosen == {"status": "ready", "programs": [real["identity"]] * len(real_stages), "boundaries": []}, chosen
    print("REAL COMPILER IMAGE -> NATIVE PROGRAM CHOICE OK")
if len(sys.argv) > 2:
    root = Path(sys.argv[2])
    failures = list(root.glob("*/*/program.conflict.json"))
    assert len(failures) == 1, failures
    path = failures[0]
    data = json.loads(path.read_text())
    value = data["stream_contract"]["request"]
    real = planner_catalogue.load_program_candidate(root, path.parent.parent.name, value)
    assert real["outcome"]["status"] == "conflict", real
    required = dict(planner_catalogue.program_requirement(value), cut_before=True)
    assert C.choose_programs([required], [real]) == {"status": "infeasible"}
    print("REAL COMPILER CONFLICT -> NATIVE REJECTION OK")


def check_request_proposals():
    from xdna_train._designs.program_catalogue import ProgramRequest

    base = {"schema": 1, "target": "npu2", "profile": planner_catalogue.catalogue()["programs"]["profile"]}
    window = {"engine": "window", "engines": ["conv"], "fragments": []}
    stages = [{"request": {**base, "engines": [engine]}, "cut_before": True}
              for engine in (window, {"engine": "dw"}, {"engine": "state"})]
    source = "0123456789abcdef"
    known = False

    def facts(cache, identity, value):
        assert identity == source
        requirement = planner_catalogue.program_requirement(value)
        caps = set(requirement["capabilities"])
        outcome = {"status": "unbuilt"}
        if known:
            if caps == {"window/engine/conv", "dw", "state"}:
                outcome = {"status": "conflict", "resource": "code", "required": 18048, "capacity": 16384}
            elif caps in ({"window/engine/conv"}, {"dw", "state"}):
                outcome = {"status": "verified"}
        return {"identity": source + "/" + ProgramRequest.from_dict(value).identity, **requirement, "outcome": outcome}

    with patch.object(planner_catalogue, "load_program_candidate", side_effect=facts):
        proposed = planner_catalogue.partition_program_requests(stages, ".", source, C.choose_programs)
        assert proposed["status"] == "needs_build"
        assert len(proposed["requests"]) == 1
        assert [e["engine"] for e in proposed["requests"][0]["request"]["engines"]] == ["window", "dw", "state"]
        known = True
        ready = planner_catalogue.partition_program_requests(stages, ".", source, C.choose_programs)
        assert ready["status"] == "ready"
        assert len(ready["boundaries"]) == 2
        assert [b["stage"] for b in ready["boundaries"]] == [0, 1]
        assert len(ready["requests"]) == 2

check_request_proposals()
print("WHOLE-STEP REQUEST PROPOSALS OK")
