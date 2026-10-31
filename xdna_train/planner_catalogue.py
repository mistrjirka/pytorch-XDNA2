"""The step planner's engine catalogue: which graph ops each engine stage
lowers, and the code fragments a stage adds to its program.

The planner core (torch_xdna_device.cpp step_plan) is generic over these
entries: it dispatches each graph node to the lowering of its op, places the
stage into a submission, and picks the program from the union of fragments.
Constraints that are not plain data (shape rules, the gradient producers an
attached epilogue can follow) are named checks implemented once in C++
beside the loader; an entry references them by name, and the loader rejects
an unknown name. Adding an op with an existing stage kind is a data change
here; a new stage kind or check is engine work in C++.

Engine and fragment names follow the compiler side (`_designs/engine_catalogue.py`,
`_designs/window_program.py`); a test keeps them in step. This module is not
a compiler input, so changing it does not invalidate built programs.
"""
from __future__ import annotations

import json

# Program fragments of the window (conv) family, in program-name order.
FRAGMENTS = ("stats", "coef", "epilogue", "phase", "pool", "max")

# One entry per lowering. stages: the stage kinds its check may make (the C++
# executors run them);
# executor: what runs it (EXECUTORS: "fwd" or "bwd": the chain executors,
# "weight_update": the optimizer node itself); needs: fragments
# the stage always adds; check: the named C++ rule that accepts the node and
# fills the stage (its own reasons when it does not); link (optional): the
# argument the stage reads from another stage, the stage kinds that may make
# it, whether that stage must share the submission, the label of its
# reasons (the planner then links and places it generically), and optionally
# the argument whose grid it runs on, a second optional argument (arg2:
# either operand may come from outside, at least one from a stage) and its
# own reason texts.
LOWERINGS = (
    {"name": "convolution", "ops": ("aten::convolution_overrideable.",), "stages": ("conv",), "executor": "fwd",
     "needs": (), "check": "convolution"},
    # The max mode needs the max fragment; the 2x2 pool run does not (the
    # check reports which).
    {"name": "max_pool", "ops": ("aten::max_pool2d_with_indices.",), "stages": ("pool",), "executor": "fwd",
     "needs": (), "check": "max_pool"},
    # Its statistics are the producing conv's epilogue: that conv must be in
    # the same submission.
    {"name": "batch_norm", "ops": ("aten::native_batch_norm.",), "stages": ("bn",), "executor": "fwd",
     "needs": ("stats", "coef"), "check": "batch_norm",
     "link": {"arg": 0, "producers": ("conv",), "local": True, "label": "BN"}},
    # The consumer's prologue applies it: its input is a stage's output.
    {"name": "activation", "ops": ("aten::leaky_relu.", "aten::relu.", "aten::leaky_relu_.", "aten::relu_."),
     "stages": ("act",), "executor": "fwd", "needs": (), "check": "activation",
     "link": {"arg": 0, "producers": ("conv", "bn", "add"), "local": True, "label": "act"}},
    # An activation backward is an epilogue of the stage that made its
    # gradient. gradient_forms: per sum of gradient terms (the planner's
    # gradient_terms, sorted) the source that builds the stage; a "rows" or
    # "stage" term may also be read as a finished tensor ("outside") when its
    # exact form is not listed. The planner also builds, without an entry: a
    # sum of finished terms (one a stage's rows) as one identity sum; one dX
    # plus finished terms as that dX with extra identity sources; a listed
    # form (slice, up, dx2, pool, dx, skip) inside adds of finished terms,
    # those as extra identity sources; else a sum as its top-level add's two
    # operands ("outside+outside"). No form: an identity pass.
    # order (first match wins); "outside" (an identity pass) is the fallback.
    {"name": "activation_backward", "ops": ("aten::leaky_relu_backward.", "aten::threshold_backward."),
     "stages": ("epi",), "executor": "bwd", "needs": ("epilogue",), "check": "activation_backward",
     "gradient_forms": (
         {"terms": ("rows",), "source": "slice"},
         {"terms": ("dx",), "source": "dx"},
         {"terms": ("up",), "source": "up"},
         {"terms": ("dx", "stage"), "source": "skip"},
         {"terms": ("dx2",), "source": "dx2"},
         {"terms": ("dxt",), "source": "dxt"},
         {"terms": ("dx2", "dx2_1x1"), "source": "dx2_pair"},
         {"terms": ("pool",), "source": "pool"},
         {"terms": ("outside", "pool"), "source": "pool"},
         {"terms": ("dx2", "outside"), "source": "add"},
         {"terms": ("outside", "outside"), "source": "add"},
     ),
     "outside_terms": ("rows", "stage")},
    # A second BatchNorm backward of one gradient adds an identity pass with
    # the epilogue (an "epi" stage) before its own stage.
    # Its sums come from the act-backward epilogue that made its gradient
    # (same submission); it runs on the grid of its input z (argument 1).
    {"name": "batch_norm_backward", "ops": ("aten::native_batch_norm_backward.",), "stages": ("bnb", "epi"), "executor": "bwd",
     "needs": ("coef",), "check": "batch_norm_backward",
     "link": {"arg": 0, "producers": ("epi",), "local": True, "label": "BN backward", "grid_arg": 1,
              "why_producer": "gradient not from an NPU act-backward epilogue",
              "why_place": "its gradient in another submission"}},
    # A forward residual add, or a backward skip sum no activation backward
    # takes. The forward add reads its operands from forward stages or from
    # outside, at least one from a stage (the link is the forward add's).
    {"name": "add", "ops": ("aten::add.Tensor", "aten::add_.Tensor"), "stages": ("add", "sum"), "executor": "fwd",
     "needs": (), "check": "add",
     "link": {"arg": 0, "arg2": 1, "producers": ("conv", "bn", "act", "add", "pool"), "local": False, "label": "add",
              "why_producer": "no NPU forward input", "why_place": "inputs not ready"}},
    # Upsample and conv backward stages only when a cat's backward reads
    # their result as channel slices; otherwise an attached epilogue takes them.
    {"name": "upsample_backward", "ops": ("aten::upsample_nearest2d_backward.",), "stages": ("up",), "executor": "bwd",
     "needs": (), "check": "upsample_backward"},
    {"name": "convolution_backward", "ops": ("aten::convolution_backward_overrideable.",), "stages": ("dx",),
     "executor": "bwd", "needs": (), "check": "convolution_backward"},
    # The optimizer step of the parameters the engine steps, with the dW of
    # each one a conv backward of the step made: one weight-update
    # submission after every dX (the weight_update program: dW, Adam, packs).
    {"name": "optimizer", "ops": ("aten::_fused_adam_.", "aten::_fused_adamw_."), "stages": ("opt", "dw"),
     "executor": "weight_update", "needs": (), "check": "optimizer"},
)

STAGE_KINDS = ("conv", "bn", "act", "add", "pool", "epi", "bnb", "sum", "dx", "up", "dw", "opt")

# Data-path profiles. A program's static configuration (FIFOs, routes, DMA
# channels) belongs to one profile; submissions of two profiles cannot share a
# program (a data-path boundary). "window": the conv family's static FIFOs, its
# program chosen from the union of the stages' fragments (conv3x3w-<set>.xclbin,
# checked against the build's resource reports). "shared": the finite-task
# profile; every engine of it is built into one image, and `families` names
# the IRON family whose streams run there and its stage subcommand. The window
# port (plan A1) moves the window engines onto "shared".
PROFILES = {
    "window": {},
    "shared": {"image": "weight_update", "families": {"conv3x3w_dw": "dw", "adam": "adam"}},
}

# The native executors (code, not data) and the profile each one's
# submissions run on.
EXECUTORS = {
    "fwd": {"profile": "window"},
    "bwd": {"profile": "window"},
    "weight_update": {"profile": "shared"},
}

# In-place ops whose written self a later reader takes as the stage's output.
IN_PLACE_OUTPUTS = ("aten::relu_.", "aten::leaky_relu_.", "aten::add_.Tensor")


def shared_image(family: str) -> tuple[str, str]:
    """The image a family's streams are built into and its stage subcommand,
    or ("", "") when the family has its own program."""
    for profile in PROFILES.values():
        if family in profile.get("families", {}):
            return profile["image"], profile["families"][family]
    return "", ""


def catalogue() -> dict:
    ops = [op for entry in LOWERINGS for op in entry["ops"]]
    if len(ops) != len(set(ops)):
        raise ValueError("an op has two lowerings")
    for entry in LOWERINGS:
        if entry["executor"] not in EXECUTORS:
            raise ValueError(f"{entry['name']}: unknown executor {entry['executor']}")
        if unknown_kinds := set(entry["stages"]) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown stage kinds {sorted(unknown_kinds)}")
        if unknown := set(entry["needs"]) - set(FRAGMENTS):
            raise ValueError(f"{entry['name']}: unknown fragments {sorted(unknown)}")
        if unknown := set(entry.get("link", {}).get("producers", ())) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown producer kinds {sorted(unknown)}")
    for name, executor in EXECUTORS.items():
        if executor["profile"] not in PROFILES:
            raise ValueError(f"executor {name}: unknown profile {executor['profile']}")
    from ._designs.program_catalogue import catalogue as programs

    return {"schema": 2, "programs": programs(), "fragments": list(FRAGMENTS), "lowerings": [dict(e) for e in LOWERINGS],
            "in_place_outputs": list(IN_PLACE_OUTPUTS), "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "executors": {k: dict(v) for k, v in EXECUTORS.items()}}


def catalogue_json() -> str:
    return json.dumps(catalogue())


def program_requirement(request: dict) -> dict:
    """Capabilities of a schema-checked cold request, with no compiler import."""
    from ._designs.program_catalogue import ProgramRequest

    value = ProgramRequest.from_dict(request).to_dict()
    capabilities = []
    for engine in value["engines"]:
        name = engine["engine"]
        if name == "window":
            capabilities.extend("window/engine/" + op for op in engine["engines"])
            capabilities.extend("window/fragment/" + fragment for fragment in engine["fragments"])
        else:
            capabilities.append(name)
    return {"profile": value["target"] + "/" + value["profile"], "capabilities": sorted(capabilities)}


def load_program_candidate(cache, source: str, request: dict) -> dict:
    """Load only source-bound compiler facts. A cold or unfinished image is pending."""
    from pathlib import Path
    import re
    from ._designs.program_catalogue import ProgramRequest, ResourceConflict

    if not isinstance(source, str) or re.fullmatch(r"[0-9a-f]{16}", source) is None:
        raise ValueError("program source identity must be 16 hexadecimal characters")
    parsed = ProgramRequest.from_dict(request)
    directory = Path(cache) / source / parsed.identity
    image = directory / "program.xclbin"
    failure = directory / "program.conflict.json"
    report = directory / "program.resources.json"
    candidate = {"identity": source + "/" + parsed.identity, **program_requirement(request),
                 "outcome": {"status": "unbuilt"}}
    path = failure if failure.exists() else report
    if not path.exists():
        if image.exists():
            raise RuntimeError(f"{image}: missing program resource report")
        return candidate
    try:
        data = json.loads(path.read_text())
        if (not isinstance(data, dict) or data.get("source_identity") != source or
                data.get("stream_contract") != parsed.stream_contract):
            raise ValueError("program outcome sources or contract differ from the request")
        if path == failure:
            if (set(data) != {"schema", "source_identity", "request", "proposal_identity", "stream_contract", "conflict", "message"} or
                    type(data["schema"]) is not int or data["schema"] != 1 or not isinstance(data["message"], str) or
                    re.fullmatch(r"[0-9a-f]{16}", data["proposal_identity"]) is None or image.exists()):
                raise ValueError("invalid program conflict publication")
            conflict = ResourceConflict.from_dict(data["conflict"])
            capacity = {"code": 16384, "core_data": 65536, "memory_tile_data": 524288}[conflict.resource]
            if conflict.capacity != capacity:
                raise ValueError("program conflict uses an unverified hardware capacity")
            candidate["outcome"] = {"status": "conflict", "resource": conflict.resource,
                                    "required": conflict.required, "capacity": conflict.capacity}
            return candidate
        # Reports precede the image's atomic publication. Do not execute a
        # half-published image, and do not turn that interval into a split.
        if not image.exists():
            return candidate
        if (data.get("schema") != 2 or data.get("program") != "shared_program" or data.get("target") != "npu2" or data.get("code_limit") != 16384 or
                any(data.get(field) is not True for field in ("code_verified", "stack_verified", "data_placement_verified")) or
                re.fullmatch(r"[0-9a-f]{16}", data["static_identity"]) is None):
            raise ValueError("unverified program resource report")
        budget = data["stack_budget"]
        if type(budget) is not int or not 0 < budget <= 65536:
            raise ValueError("invalid program stack budget")
        cores, tiles = data["cores"], set()
        if not isinstance(cores, list) or len(cores) != 32:
            raise ValueError("program report must cover all 32 cores")
        for core in cores:
            column, row = core["column"], core["row"]
            code, end = core["code_end"], core["data"]["end"]
            stack, reserved = core["stack"]["worst_case"], core["stack"]["reserved"]
            if (any(type(value) is not int for value in (column, row, code, end, stack, reserved)) or
                    not (0 <= column < 8 and 2 <= row < 6 and 0 <= code <= 16384 and 0 <= end <= 65536 and
                         0 <= stack <= reserved == budget <= end) or (column, row) in tiles):
                raise ValueError("program resource observations exceed capacity or repeat a core")
            tiles.add((column, row))
        candidate["outcome"] = {"status": "verified"}
        return candidate
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"{path}: unreadable program outcome") from error


def merge_program_requests(requests: list[dict]) -> dict:
    """Canonical engine union. Shapes and scalar parameters stay in stage streams."""
    from ._designs.engine_catalogue import ENGINES, FRAGMENT_KERNELS
    from ._designs.program_catalogue import IMAGE_ENGINES, ProgramRequest

    if not requests:
        raise ValueError("a program union needs at least one request")
    merged = {}
    operations, fragments = set(), set()
    for value in requests:
        request = ProgramRequest.from_dict(value).to_dict()
        for engine in request["engines"]:
            name = engine["engine"]
            merged[name] = engine
            if name == "window":
                operations.update(engine["engines"])
                fragments.update(engine["fragments"])
    if "window" in merged:
        merged["window"] = {"engine": "window", "engines": [e for e in ENGINES if e in operations],
                            "fragments": [f for f in FRAGMENT_KERNELS if f in fragments]}
    engines = [merged[name] for name in IMAGE_ENGINES if name in merged]
    return ProgramRequest.from_dict({**request, "engines": engines}).to_dict()


def partition_program_requests(stages: list[dict], cache, source: str, choose) -> dict:
    """Propose only necessary compiler jobs, then choose over the whole step."""
    from ._designs.program_catalogue import ProgramRequest

    needs, primitives = [], {}
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) != {"request", "cut_before"} or type(stage["cut_before"]) is not bool:
            raise ValueError("a program stage needs a request and boolean cut_before")
        value = merge_program_requests([stage["request"]])
        primitives[ProgramRequest.from_dict(value).identity] = value
        needs.append({**program_requirement(value), "cut_before": stage["cut_before"]})
    requests = {}
    for value in primitives.values():
        additions = [value, *(merge_program_requests([other, value]) for other in requests.values())]
        for item in additions:
            requests[ProgramRequest.from_dict(item).identity] = item
    # Distinct requirements, not layers or shapes, bound this union closure.
    # Do not restrict proposals to adjacent stages: an existing image can serve
    # later submissions too. Unknown unions remain build proposals, not facts.
    candidates = [load_program_candidate(cache, source, value) for value in requests.values()]
    coverage = {c["identity"]: {i for i, s in enumerate(needs) if c["profile"] == s["profile"] and
                              set(s["capabilities"]) <= set(c["capabilities"])} for c in candidates}
    known = [c for c in candidates if c["outcome"]["status"] == "verified"]
    unbuilt = [c for c in candidates if c["outcome"]["status"] == "unbuilt"]

    def dominated(candidate, others):
        current = coverage[candidate["identity"]]
        return any(current <= coverage[other["identity"]] and
                   (current != coverage[other["identity"]] or other["identity"] < candidate["identity"])
                   for other in others)

    frontier = [c for c in candidates if c["outcome"]["status"] == "conflict"]
    frontier.extend(c for c in known if not dominated(c, known))
    frontier.extend(c for c in unbuilt if not dominated(c, unbuilt) and
                    not any(coverage[c["identity"]] <= coverage[other["identity"]] for other in known))
    result = choose(needs, frontier)
    if result["status"] == "needs_composition":
        # Keep exact boundary evidence even when a coverage-equivalent request
        # was removed from the optimistic frontier.
        result = choose(needs, candidates)
    if result["status"] in ("ready", "needs_build"):
        selected = set(result["programs"])
        result["requests"] = [{"identity": c["identity"], "request": requests[c["identity"].split("/")[-1]]}
                              for c in candidates if c["identity"] in selected]
    return result


def lowered_program_stages(submissions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Use emitted streams, not graph stage labels, as program requirements."""
    from ._designs.engine_catalogue import window_stream_requirements
    from ._designs.program_catalogue import IMAGE_ENGINES, PROFILE, TARGET, ProgramRequest

    if not isinstance(submissions, list):
        raise ValueError("lowered submissions must be a list")
    families = {entry.family: name for name, entry in IMAGE_ENGINES.items()}
    stages, streams = [], []
    for i, submission in enumerate(submissions):
        if (not isinstance(submission, dict) or set(submission) != {"program", "phase", "streams"} or
                any(not isinstance(submission[name], str) or not submission[name] for name in ("program", "phase")) or
                not isinstance(submission["streams"], list) or not submission["streams"]):
            raise ValueError("invalid lowered submission")
        for j, stream in enumerate(submission["streams"]):
            if (not isinstance(stream, dict) or set(stream) != {"family", "key", "arguments", "selectors", "request"} or
                    any(not isinstance(stream[name], str) or not stream[name] for name in ("family", "key", "arguments")) or
                    stream["family"] not in families or not isinstance(stream["selectors"], dict)):
                raise ValueError("invalid lowered stream")
            engine = {"engine": families[stream["family"]]}
            if engine["engine"] == "window":
                name, fragments = window_stream_requirements(stream["selectors"])
                engine.update(engines=[name], fragments=list(fragments))
            elif stream["selectors"]:
                raise ValueError("non-window stream has window selectors")
            request = ProgramRequest.from_dict({"schema": 1, "target": TARGET, "profile": PROFILE, "engines": [engine]}).to_dict()
            if ProgramRequest.from_dict(stream["request"]).to_dict() != request:
                raise ValueError("native stream requirement differs from compiler catalogue")
            # Generic streams finish with a full worker-tail barrier, including
            # DMA-only movers. Host submission breaks do not require image cuts.
            stages.append({"request": request, "cut_before": True})
            streams.append({"submission": i, "stream": j, "family": stream["family"], "key": stream["key"],
                            "arguments": stream["arguments"]})
    return stages, streams


def partition_lowered_streams(submissions: list[dict], cache, source: str, choose) -> dict:
    stages, streams = lowered_program_stages(submissions)
    return {**partition_program_requests(stages, cache, source, choose), "streams": streams}
