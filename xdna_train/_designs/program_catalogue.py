"""Cold program requests and runtime ABI, independent of IRON and build reports."""
from dataclasses import dataclass
import hashlib
import json

if __package__:
    from .engine_catalogue import ProgramSelection, WINDOW_STREAM_MODES, WINDOW_STREAM_ATTACHMENTS, WINDOW_STREAM_FIELDS, ENGINES
else:
    from engine_catalogue import ProgramSelection, WINDOW_STREAM_MODES, WINDOW_STREAM_ATTACHMENTS, WINDOW_STREAM_FIELDS, ENGINES


PROFILE = "broadcast_split_one_hot_v1"
TARGET = "npu2"
# Every stream uses the existing five-pointer XRT ABI. Region one of its
# last argument is private completion storage, never part of a saved tensor.
STREAM_ABI = {"arguments": 5, "completion": {"argument": 4, "region_bytes": 1 << 28, "bytes": 128}}


@dataclass(frozen=True)
class ImageEngineSpec:
    family: str
    adapter: str
    prefix: str
    submission_prefix: str = ""


IMAGE_ENGINES = {
    "window": ImageEngineSpec("conv3x3w", "window_engine", ""),
    "dw": ImageEngineSpec("conv3x3w_dw", "dw_engine", "dw_", "dw:"),
    "state": ImageEngineSpec("adam", "optimizer_engine", "adam_", "adam:"),
}


@dataclass(frozen=True)
class WindowRequest:
    selection: ProgramSelection
    name = "window"

    def to_dict(self):
        return {"engine": self.name, "engines": list(self.selection.engines),
                "fragments": list(self.selection.fragments)}


@dataclass(frozen=True)
class DwRequest:
    name = "dw"

    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class OptimizerRequest:
    name = "state"

    def to_dict(self):
        return {"engine": self.name}


EngineRequest = WindowRequest | DwRequest | OptimizerRequest


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}: expected fields {', '.join(keys)}")
    return value


def _names(value, label):
    if not isinstance(value, list) or any(not isinstance(name, str) for name in value):
        raise ValueError(f"{label}: expected a list of names")
    return tuple(value)


def parse_engine(value):
    if not isinstance(value, dict):
        raise ValueError("engine request must be an object")
    name = value.get("engine")
    if name == "window":
        obj = _object(value, ("engine", "engines", "fragments"), "window request")
        return WindowRequest(ProgramSelection(_names(obj["engines"], "window engines"),
                                              _names(obj["fragments"], "window fragments")))
    _object(value, ("engine",), "engine request")
    if name == "dw":
        return DwRequest()
    if name == "state":
        return OptimizerRequest()
    raise ValueError(f"unknown image engine: {name!r}")


@dataclass(frozen=True)
class ProgramRequest:
    engines: tuple[EngineRequest, ...]

    def __post_init__(self):
        if (not isinstance(self.engines, tuple) or not self.engines or
                any(not isinstance(e, (WindowRequest, DwRequest, OptimizerRequest)) for e in self.engines)):
            raise ValueError("program request needs engine variants")
        if len({e.name for e in self.engines}) != len(self.engines):
            raise ValueError("program request engines must be unique")

    @classmethod
    def from_dict(cls, value):
        obj = _object(value, ("schema", "target", "profile", "engines"), "program request")
        if type(obj["schema"]) is not int or obj["schema"] != 1 or obj["target"] != TARGET or obj["profile"] != PROFILE:
            raise ValueError("unsupported program request schema, target or profile")
        if not isinstance(obj["engines"], list):
            raise ValueError("program request engines must be a list")
        return cls(tuple(parse_engine(e) for e in obj["engines"]))

    def to_dict(self):
        return {"schema": 1, "target": TARGET, "profile": PROFILE, "engines": [e.to_dict() for e in self.engines]}

    @property
    def identity(self):
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    def engine_for(self, family):
        for engine in self.engines:
            if IMAGE_ENGINES[engine.name].family == family:
                return engine
        raise ValueError(f"program request does not include family {family!r}")

    @property
    def stream_contract(self):
        # Return independent JSON data. A caller cannot mutate catalogue state.
        return {"schema": 1, "request": self.to_dict(), "request_identity": self.identity,
                **json.loads(json.dumps(STREAM_ABI))}


def catalogue():
    return {"schema": 1, "target": TARGET, "profile": PROFILE,
            "stream_abi": json.loads(json.dumps(STREAM_ABI)),
            "window_stream": {"fields": list(WINDOW_STREAM_FIELDS),
                              "modes": [{"engine": m["engine"], "any": list(m["any"])} for m in WINDOW_STREAM_MODES],
                              "attachments": dict(WINDOW_STREAM_ATTACHMENTS),
                              "compatible": {name: list(e.fragments) for name, e in ENGINES.items()}},
            "engines": {name: {"family": e.family, "adapter": e.adapter, "prefix": e.prefix,
                                "submission_prefix": e.submission_prefix}
                        for name, e in IMAGE_ENGINES.items()}}


@dataclass(frozen=True)
class ResourceConflict:
    resource: str
    required: int
    capacity: int
    evidence: dict

    def __post_init__(self):
        if self.resource not in ("code", "core_data", "memory_tile_data"):
            raise ValueError("unknown program resource")
        if (type(self.required) is not int or type(self.capacity) is not int or
                self.capacity <= 0 or self.required <= self.capacity):
            raise ValueError("a resource conflict must exceed its positive capacity")
        if not isinstance(self.evidence, dict) or not self.evidence:
            raise ValueError("a resource conflict needs verified evidence")

    def to_dict(self):
        return {"resource": self.resource, "required": self.required, "capacity": self.capacity,
                "evidence": self.evidence}

    @classmethod
    def from_dict(cls, value):
        obj = _object(value, ("resource", "required", "capacity", "evidence"), "resource conflict")
        return cls(**obj)
