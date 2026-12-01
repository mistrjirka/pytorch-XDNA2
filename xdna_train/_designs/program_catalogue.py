"""Cold program requests and runtime ABI, independent of IRON and build reports."""
from dataclasses import dataclass
import hashlib
import json

if __package__:
    from .engine_catalogue import ProgramSelection, WINDOW_STREAM_MODES, WINDOW_STREAM_ATTACHMENTS, WINDOW_STREAM_FIELDS, ENGINES
    from .grouped_spatial import FAMILIES as GROUPED_SPATIAL
else:
    from engine_catalogue import ProgramSelection, WINDOW_STREAM_MODES, WINDOW_STREAM_ATTACHMENTS, WINDOW_STREAM_FIELDS, ENGINES
    from grouped_spatial import FAMILIES as GROUPED_SPATIAL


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
    **{family: ImageEngineSpec(family, family+'_engine', family+'_', family+':') for family in GROUPED_SPATIAL},
    "window": ImageEngineSpec("conv3x3w", "window_engine", ""),
    "spatial_window": ImageEngineSpec("spatial_window", "spatial_window_engine", "spatial_window_", "spatial_window:"),
    "spatial_window_bias": ImageEngineSpec("spatial_window_bias", "spatial_window_bias_engine", "spatial_window_bias_", "spatial_window_bias:"),
    "dw": ImageEngineSpec("conv3x3w_dw", "dw_engine", "dw_", "dw:"),
    "dw_spatial": ImageEngineSpec("dw_spatial", "spatial_dw_engine", "dw_spatial_", "dw_spatial:"),
    "dw_dilated": ImageEngineSpec("dw_dilated", "dilated_dw_engine", "dw_dilated_", "dw_dilated:"),
    "state": ImageEngineSpec("adam", "optimizer_engine", "adam_", "adam:"),
    "dense_adam": ImageEngineSpec("dense_adam", "dense_optimizer_engine", "dense_adam_", "dense_adam:"),
    "conv_adam": ImageEngineSpec("conv_adam", "conv_optimizer_engine", "conv_adam_", "conv_adam:"),
    "conv4_adam": ImageEngineSpec("conv4_adam", "conv4_optimizer_engine", "conv4_adam_", "conv4_adam:"),
    "parameter_pack": ImageEngineSpec("parameter_pack", "parameter_pack_engine", "parameter_pack_", "parameter_pack:"),
    "copy": ImageEngineSpec("copy", "copy_engine", "copy_", "copy:"),
    "compact_phase_split": ImageEngineSpec("compact_phase_split", "compact_phase_split_engine",
                                           "compact_phase_split_", "compact_phase_split:"),
    "halfword_copy": ImageEngineSpec("halfword_copy", "halfword_copy_engine", "halfword_copy_", "halfword_copy:"),
    "adaptive_pool": ImageEngineSpec("adaptive_pool", "adaptive_pool_engine", "adaptive_pool_", "adaptive_pool:"),
    "adaptive_sweep": ImageEngineSpec("adaptive_sweep", "adaptive_sweep_engine", "adaptive_sweep_", "adaptive_sweep:"),
    "max_pool_stripe": ImageEngineSpec("max_pool_stripe", "max_pool_stripe_engine", "max_pool_stripe_", "max_pool_stripe:"),
    "float_loss": ImageEngineSpec("float_loss", "float_loss_engine", "float_loss_", "float_loss:"),
    "float_mean": ImageEngineSpec("float_mean", "float_mean_engine", "float_mean_", "float_mean:"),
    "float_reduce": ImageEngineSpec("float_reduce", "float_reduce_engine", "float_reduce_", "float_reduce:"),
    "float_elementwise": ImageEngineSpec("float_elementwise", "float_elementwise_engine", "float_elementwise_", "float_elementwise:"),
    "float_sigmoid": ImageEngineSpec("float_sigmoid", "float_sigmoid_engine", "float_sigmoid_", "float_sigmoid:"),
    "float_bn": ImageEngineSpec("float_bn", "float_bn_engine", "float_bn_", "float_bn:"),
    "float_ce": ImageEngineSpec("float_ce", "float_ce_engine", "float_ce_", "float_ce:"),
    "float_ce_log": ImageEngineSpec("float_ce_log", "float_ce_log_engine", "float_ce_log_", "float_ce_log:"),
    "float_ce_nll": ImageEngineSpec("float_ce_nll", "float_ce_nll_engine", "float_ce_nll_", "float_ce_nll:"),
}


@dataclass(frozen=True)
class WindowRequest:
    selection: ProgramSelection
    name = "window"

    def to_dict(self):
        return {"engine": self.name, "engines": list(self.selection.engines),
                "fragments": list(self.selection.fragments)}


@dataclass(frozen=True)
class SpatialWindowRequest:
    name = 'spatial_window'

    def to_dict(self):
        return {'engine': self.name}


@dataclass(frozen=True)
class SpatialWindowBiasRequest(SpatialWindowRequest):
    name = 'spatial_window_bias'


@dataclass(frozen=True)
class DwRequest:
    name = "dw"

    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class SpatialDwRequest:
    name = 'dw_spatial'

    def to_dict(self):
        return {'engine': self.name}


@dataclass(frozen=True)
class DilatedDwRequest(SpatialDwRequest):
    name = 'dw_dilated'


@dataclass(frozen=True)
class GroupedSpatialRequest:
    name: str

    def __post_init__(self):
        if self.name not in GROUPED_SPATIAL:
            raise ValueError('invalid grouped spatial request')

    def to_dict(self):
        return {'engine': self.name}


@dataclass(frozen=True)
class OptimizerRequest:
    name = "state"

    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class DenseOptimizerRequest(OptimizerRequest):
    name = 'dense_adam'


@dataclass(frozen=True)
class ConvOptimizerRequest(OptimizerRequest):
    name = 'conv_adam'


@dataclass(frozen=True)
class Conv4OptimizerRequest(OptimizerRequest):
    name = 'conv4_adam'


@dataclass(frozen=True)
class ParameterPackRequest:
    name = "parameter_pack"
    fragment_order = ('bias', 'pack')
    fragments: tuple[str, ...] = ('pack',)

    def __post_init__(self):
        if not self.fragments or self.fragments != tuple(f for f in self.fragment_order if f in self.fragments):
            raise ValueError('invalid ParameterPack handler fragments')

    def require(self, fragment):
        if fragment not in self.fragments:
            raise ValueError(f'{self.name} image lacks handler {fragment}')

    def to_dict(self):
        return {"engine": self.name, "fragments": list(self.fragments)}


@dataclass(frozen=True)
class AdaptivePoolRequest:
    name = "adaptive_pool"
    def to_dict(self):
        return {"engine":self.name}


@dataclass(frozen=True)
class FloatLossRequest:
    name = "float_loss"
    # The legacy widen fragment is for the isolated raw A/B fixtures.
    fragment_order = ('frame', 'add', 'threshold', 'bias', 'legacy_widen')
    fragments: tuple[str, ...] = ('frame',)

    def __post_init__(self):
        if not self.fragments or self.fragments != tuple(f for f in self.fragment_order if f in self.fragments):
            raise ValueError('invalid FloatLoss handler fragments')

    def to_dict(self):
        return {'engine':self.name,'fragments':list(self.fragments)} if self.name=='float_loss' else {'engine':self.name}

    def require(self, fragment):
        if fragment not in self.fragments:raise ValueError(f'{self.name} image lacks handler {fragment}')


@dataclass(frozen=True)
class FloatElementwiseRequest:
    name = "float_elementwise"
    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class FloatSigmoidRequest:
    name = "float_sigmoid"
    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class FloatBNRequest:
    name = "float_bn"
    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class FloatCERequest:
    name = "float_ce"
    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class CopyRequest:
    name = "copy"

    def to_dict(self):
        return {"engine": self.name}


@dataclass(frozen=True)
class HalfwordCopyRequest(CopyRequest):
    name = "halfword_copy"


@dataclass(frozen=True)
class CompactPhaseSplitRequest(CopyRequest):
    name = "compact_phase_split"


@dataclass(frozen=True)
class FloatReduceRequest:
    name = "float_reduce"
    fragment_order = ('bf16','bf16_map','blocked','blocked_map','edge','float','map','norm','stats','relu','cast')
    fragments: tuple[str, ...] = fragment_order[:-1]

    def __post_init__(self):
        if not self.fragments or self.fragments != tuple(f for f in self.fragment_order if f in self.fragments):
            raise ValueError('invalid FloatReduce handler fragments')

    def to_dict(self): return {'engine': self.name, 'fragments': list(self.fragments)}

    def require(self, fragment):
        if fragment not in self.fragments:
            raise ValueError(f'{self.name} image lacks handler {fragment}')


@dataclass(frozen=True)
class FloatCELogRequest(FloatCERequest):
    name = "float_ce_log"
    fragments: tuple[str, ...] = ('rows','sweeps')

    def __post_init__(self):
        if not self.fragments or self.fragments != tuple(f for f in ('rows','sweeps') if f in self.fragments):
            raise ValueError('invalid log-softmax handler fragments')

    def to_dict(self): return {'engine': self.name, 'fragments': list(self.fragments)}

    def require(self, fragment):
        if fragment not in self.fragments:
            raise ValueError(f'{self.name} image lacks handler {fragment}')

@dataclass(frozen=True)
class FloatCENllRequest(FloatCERequest):
    name = "float_ce_nll"
    fragments: tuple[str, ...] = ('fitted', 'indexed')

    def __post_init__(self):
        if not self.fragments or self.fragments != tuple(f for f in ('fitted','indexed') if f in self.fragments):
            raise ValueError('invalid NLL handler fragments')

    def to_dict(self):
        return {'engine': self.name, 'fragments': list(self.fragments)}

    def require(self, fragment):
        if fragment not in self.fragments:
            raise ValueError(f'{self.name} image lacks handler {fragment}')

@dataclass(frozen=True)
class AdaptiveSweepRequest(AdaptivePoolRequest):
    name = 'adaptive_sweep'


@dataclass(frozen=True)
class MaxPoolStripeRequest(AdaptivePoolRequest):
    name = 'max_pool_stripe'


@dataclass(frozen=True)
class FloatMeanRequest(FloatLossRequest):
    name = 'float_mean'


EngineRequest = CopyRequest | WindowRequest | SpatialWindowRequest | DwRequest | SpatialDwRequest | GroupedSpatialRequest | OptimizerRequest | ParameterPackRequest | AdaptivePoolRequest | FloatLossRequest | FloatElementwiseRequest | FloatSigmoidRequest | FloatBNRequest | FloatCERequest | FloatReduceRequest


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
    if name in ('float_ce_nll','float_ce_log','float_reduce','float_loss','parameter_pack') and 'fragments' in value:
        obj=_object(value,('engine','fragments'),'row engine request')
        cls={'float_ce_nll':FloatCENllRequest,'float_ce_log':FloatCELogRequest,'float_reduce':FloatReduceRequest,'float_loss':FloatLossRequest,'parameter_pack':ParameterPackRequest}[name]
        return cls(_names(obj['fragments'],'row handler fragments'))
    _object(value, ("engine",), "engine request")
    if name == "dw":
        return DwRequest()
    if name == 'spatial_window':
        return SpatialWindowRequest()
    if name == 'spatial_window_bias':
        return SpatialWindowBiasRequest()
    if name == 'dw_spatial':
        return SpatialDwRequest()
    if name == 'dw_dilated':
        return DilatedDwRequest()
    if name in GROUPED_SPATIAL:
        return GroupedSpatialRequest(name)
    if name == "state":
        return OptimizerRequest()
    if name == 'dense_adam':
        return DenseOptimizerRequest()
    if name == 'conv_adam':
        return ConvOptimizerRequest()
    if name == 'conv4_adam':
        return Conv4OptimizerRequest()
    if name == "parameter_pack":
        return ParameterPackRequest()
    if name == "copy":
        return CopyRequest()
    if name == "halfword_copy":
        return HalfwordCopyRequest()
    if name == "compact_phase_split":
        return CompactPhaseSplitRequest()
    if name == "adaptive_sweep":
        return AdaptiveSweepRequest()
    if name == "max_pool_stripe":
        return MaxPoolStripeRequest()
    if name == "adaptive_pool":
        return AdaptivePoolRequest()
    if name == 'float_mean':
        return FloatMeanRequest()
    if name == "float_loss":
        return FloatLossRequest()
    if name == "float_reduce":
        return FloatReduceRequest()
    if name == "float_elementwise":
        return FloatElementwiseRequest()
    if name == "float_sigmoid":
        return FloatSigmoidRequest()
    if name == "float_bn":
        return FloatBNRequest()
    if name == "float_ce_log":
        return FloatCELogRequest()
    if name == "float_ce_nll":
        return FloatCENllRequest()
    if name == "float_ce":
        return FloatCERequest()
    raise ValueError(f"unknown image engine: {name!r}")


@dataclass(frozen=True)
class ProgramRequest:
    engines: tuple[EngineRequest, ...]

    def __post_init__(self):
        if (not isinstance(self.engines, tuple) or not self.engines or
                any(not isinstance(e, (CopyRequest, WindowRequest, SpatialWindowRequest, DwRequest, SpatialDwRequest, GroupedSpatialRequest, OptimizerRequest, ParameterPackRequest, AdaptivePoolRequest, FloatLossRequest, FloatElementwiseRequest, FloatSigmoidRequest, FloatBNRequest, FloatCERequest, FloatReduceRequest)) for e in self.engines)):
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
