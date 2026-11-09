"""Native cold coordination over fixtures and actual emitted zoo schedules."""
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile

from xdna_train import device, planner_catalogue
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS
from xdna_train._designs.program_catalogue import PROFILE, DwRequest, OptimizerRequest, ProgramRequest, WindowRequest
from xdna_train._designs.engine_catalogue import ProgramSelection
from xdna_train._designs.program_outcome import export_program_outcome
from test_program_outcome import report, conflict, SOURCE

C = device._C
window = WindowRequest(ProgramSelection(("conv",), ()))
request = lambda *engines: ProgramRequest(tuple(engines))
canonical = lambda value: json.dumps(value.to_dict(), sort_keys=True, separators=(",", ":"))
fields = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
streams = [{"family": family, "key": key, "arguments": arguments, "selectors": selectors}
           for family, key, arguments, selectors in (("conv3x3w", "window", "--groups 1 --wp 18 --chunks 2", fields),
                                                      ("conv3x3w_dw", "gradient", "--groups 1 --wp 18 --chunks 2", {}),
                                                      ("adam", "optimizer", "--chunks 160", {}))]


def publish(root, value, rejected=False):
    directory = Path(root) / SOURCE / value.identity
    directory.mkdir(parents=True)
    data = conflict() if rejected else report()
    data["stream_contract"] = value.stream_contract
    if rejected:
        data["request"] = [[e["engine"], e["engine"]] for e in value.to_dict()["engines"]]
    path = directory / ("program.conflict.json" if rejected else "program.resources.json")
    path.write_text(json.dumps(data))
    if not rejected:
        (directory / "program.xclbin").write_bytes(b"fixture, never executed")
    return export_program_outcome(root, SOURCE, value.to_dict())


with tempfile.TemporaryDirectory() as root:
    cold = C.coordinate_program_streams(streams, root, SOURCE)
    full = request(window, DwRequest(), OptimizerRequest())
    assert cold["status"] == "needs_build" and cold["programs"] == [canonical(full)]
    assert len(cold["builds"]) == 1
    job = cold["builds"][0]
    assert job["request"] == canonical(full) and job["arguments"] == streams[job["seed"]]["arguments"]
    full_path = publish(root, full, True)
    publish(root, request(window))
    update = request(DwRequest(), OptimizerRequest())
    update_path = publish(root, update)
    ready = C.coordinate_program_streams(streams, root, SOURCE)
    assert ready["status"] == "ready" and ready["programs"] == [canonical(request(window)), canonical(update), canonical(update)]
    assert [b["stage"] for b in ready["boundaries"]] == [0, 1]
    assert all(b["resource"] == "core_data" and b["required"] == 65984 for b in ready["boundaries"])
    assert len(ready["images"]) == 2 and not ready["builds"]
    # An existing image can serve a later host flush even if this flush does
    # not need all its engines. Do not rebuild a dW-only image at equal cost.
    only_dw = C.coordinate_program_streams([streams[1]], root, SOURCE)
    assert only_dw["status"] == "ready" and only_dw["programs"] == [canonical(update)] and not only_dw["builds"]
    again = [streams[1], streams[0], streams[1]]
    optimistic = C.coordinate_program_streams(again, root, SOURCE)
    smaller = request(window, DwRequest())
    assert optimistic["status"] == "needs_build" and optimistic["programs"] == [canonical(smaller)]
    # A larger rejected composition cannot prove that a smaller one fails.
    publish(root, smaller, True)
    reused = C.coordinate_program_streams(again, root, SOURCE)
    assert reused["status"] == "ready" and reused["programs"] == [canonical(update), canonical(request(window)), canonical(update)]
    assert [b["stage"] for b in reused["boundaries"]] == [1, 2]
    full_bytes = full_path.read_bytes()
    full_path.unlink()
    # The rejected window + dW union is inside the missing union: it proves
    # that split without compiling the whole step.
    missing_union = C.coordinate_program_streams(again, root, SOURCE)
    assert missing_union["status"] == "ready" and missing_union["programs"] == reused["programs"]
    assert not missing_union["builds"] and len(missing_union["boundaries"]) == 2
    full_path.write_bytes(full_bytes)
    blocked = C.coordinate_program_streams(streams, root, SOURCE, [True, False, True])
    assert blocked["status"] == "infeasible"
    assert C.coordinate_program_streams([], root, SOURCE)["status"] == "ready"
    for bad_streams, cuts in (([{**streams[0], "key": ""}], None),
                               ([{**streams[0], "selectors": {}}], None),
                               ([{**streams[0], "selectors": {**fields, "stats": True}}], None),
                               (streams, [True]), (streams, [True, 1, True])):
        try:
            C.coordinate_program_streams(bad_streams, root, SOURCE, cuts)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError((bad_streams, cuts))
    before = update_path.read_bytes()
    capability_start = 52 + len(canonical(update).encode())
    old_length = 4 + sum(4 + len(s.encode()) for s in ("dw", "state"))
    forged = bytearray(before[:capability_start] + struct.pack("<II", 1, 5) + b"state" + before[capability_start + old_length:])
    struct.pack_into("<I", forged, 8, len(forged))
    update_path.write_bytes(forged)
    try:
        C.coordinate_program_streams([streams[1]], root, SOURCE)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("native coordinator trusted capabilities that differ from the canonical request")
    finally:
        update_path.write_bytes(before)

# A newly registered image family needs no native planner case. Its actual
# arithmetic/executor support is separate engine work, not claimed by this test.
original = planner_catalogue.catalogue()
extended = copy.deepcopy(original)
extended["programs"]["engines"]["extension"] = {"family": "new_family", "adapter": "unused", "prefix": "new_"}
try:
    C.set_planner_catalogue(extended)
    with tempfile.TemporaryDirectory() as root:
        added = C.coordinate_program_streams([{"family": "new_family", "key": "rows", "arguments": "--rows 16", "selectors": {}}], root, SOURCE)
    assert added["status"] == "needs_build"
    assert json.loads(added["builds"][0]["request"])["engines"] == [{"engine": "extension"}]
finally:
    C.set_planner_catalogue(original)
print("NATIVE COLD COORDINATION FIXTURES OK", flush=True)

if len(sys.argv) > 1:
    traces = json.loads(Path(sys.argv[1]).read_text())
    root = Path(sys.argv[2])
    sources = [p for p in root.iterdir() if p.is_dir() and len(p.name) == 16]
    assert len(sources) == 1, sources
    source = sources[0].name
    programs = {}
    for name, trace in traces.items():
        submitted = trace["lowered"][2]
        flat = [{k: stream[k] for k in ("family", "key", "arguments", "selectors")}
                for submission in submitted for stream in submission["streams"]]
        result = C.coordinate_program_streams(flat, str(root), source)
        assert result["status"] in ("ready", "needs_build"), result
        for job in result["builds"]:
            parsed = ProgramRequest.from_dict(json.loads(job["request"]))
            needed, _ = planner_catalogue.lowered_program_stages(submitted)
            assert set(planner_catalogue.program_requirement(needed[job["seed"]]["request"])["capabilities"]) <= set(
                planner_catalogue.program_requirement(parsed.to_dict())["capabilities"])
            assert job["family"] == flat[job["seed"]]["family"] and job["arguments"] == flat[job["seed"]]["arguments"]
        if name == "conv_autoencoder":
            # build_observed_extra.py built every job this model needs, so it is
            # ready. Each boundary must rest on a verified resource conflict. The
            # number of programs per step is reviewed data: the gate compares it
            # (check_programs.py), since the split points move with every stream
            # the schedule gains or loses.
            assert result["status"] == "ready", result
            assert all(b["resource"] in ("code", "core_data") and b["required"] > b["capacity"]
                       for b in result["boundaries"]), result["boundaries"]
            programs[name] = max(1, len(result["boundaries"]))
        print(name, len(flat), result["status"], len(result["builds"]),
              [(b["stage"], b["resource"], b["required"]) for b in result["boundaries"]], flush=True)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(programs))
    print("ACTUAL LOWERED STREAMS -> NATIVE CACHE AND COLD COORDINATION OK", programs, flush=True)
