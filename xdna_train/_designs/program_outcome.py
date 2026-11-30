"""Source-bound compiler facts and the native cold-result transport, without IRON."""
import json

if __package__:
    from .program_catalogue import ProgramRequest, ResourceConflict
else:
    from program_catalogue import ProgramRequest, ResourceConflict


def program_requirement(request: dict) -> dict:
    """Capabilities of a schema-checked cold request, with no compiler import."""

    value = ProgramRequest.from_dict(request).to_dict()
    capabilities = []
    for engine in value["engines"]:
        name = engine["engine"]
        if name == "window":
            capabilities.extend("window/engine/" + op for op in engine["engines"])
        else:
            capabilities.append(name)
        capabilities.extend(f"{name}/fragment/{fragment}" for fragment in engine.get("fragments", ()))
    return {"profile": value["target"] + "/" + value["profile"], "capabilities": sorted(capabilities)}


def _read_program_candidate(cache, source: str, request: dict) -> tuple[dict, dict | None]:
    """Load only source-bound compiler facts. A cold or unfinished image is pending."""
    from pathlib import Path
    import re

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
    data = None
    if not path.exists():
        if image.exists():
            raise RuntimeError(f"{image}: missing program resource report")
        return candidate, data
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
            return candidate, data
        # Reports precede the image's atomic publication. Do not execute a
        # half-published image, and do not turn that interval into a split.
        if not image.exists():
            return candidate, data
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
        return candidate, data
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError(f"{path}: unreadable program outcome") from error


def load_program_candidate(cache, source: str, request: dict) -> dict:
    return _read_program_candidate(cache, source, request)[0]


def export_program_outcome(cache, source: str, request: dict):
    """Publish only checked final facts. Missing/unfinished results stay pending."""
    from pathlib import Path
    import struct
    import tempfile

    candidate, data = _read_program_candidate(cache, source, request)
    status = candidate["outcome"]["status"]
    if status == "unbuilt":
        return None
    parsed = ProgramRequest.from_dict(request)
    canonical = json.dumps(parsed.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    if len(canonical) > 8192:
        raise ValueError("program request exceeds native transport limit")
    body = struct.pack("<I16s16sI", 1 if status == "verified" else 2, source.encode(), parsed.identity.encode(), len(canonical)) + canonical
    capabilities = candidate["capabilities"]
    body += struct.pack("<I", len(capabilities))
    for name in capabilities:
        encoded_name = name.encode()
        body += struct.pack("<I", len(encoded_name)) + encoded_name
    if status == "verified":
        body += struct.pack("<16sII", data["static_identity"].encode(), data["stack_budget"], len(data["cores"]))
        for core in data["cores"]:
            body += struct.pack("<6I", core["column"], core["row"], core["code_end"], core["data"]["end"],
                                core["stack"]["worst_case"], core["stack"]["reserved"])
    else:
        conflict = candidate["outcome"]
        if conflict["required"] > (1 << 63) - 1:
            raise ValueError("program conflict exceeds native integer range")
        body += struct.pack("<IQQ", ("code", "core_data", "memory_tile_data").index(conflict["resource"]),
                            conflict["required"], conflict["capacity"])
    encoded = b"XDNAOUT2" + struct.pack("<I", 12 + len(body)) + body
    if len(encoded) > 16384:
        raise ValueError("program outcome exceeds native transport limit")
    directory = Path(cache) / source / parsed.identity
    path = directory / "program.outcome"
    # An owned temporary path permits concurrent warm stream lowerings.
    # The complete descriptor appears only after the image/conflict was checked.
    with tempfile.NamedTemporaryFile(prefix=".program.outcome.", dir=directory, delete=False) as temporary:
        temporary.write(encoded)
    Path(temporary.name).replace(path)
    return path
