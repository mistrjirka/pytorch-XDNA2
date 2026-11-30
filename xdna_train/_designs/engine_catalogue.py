"""Engine/kernel dependencies for program assembly, independent of IRON."""
from dataclasses import dataclass
from enum import Enum


class ChunkKind(Enum):
    WINDOW = "bf16_window_64"
    TILE = "bf16_tile_64x128"
    COEFFICIENTS = "coefficient_objects"
    COPY = "bf16_copy"


@dataclass(frozen=True)
class EngineSpec:
    input: ChunkKind
    output: ChunkKind
    kernels: tuple[str, ...]
    fragments: tuple[str, ...] = ()
    body: str | None = None


# Tagged output exports read a finished producer tile without changing it.
# Each name compiles one unary operation into the shared export kernel. The
# value is its bit in UNARY_EXPORT_MASK. Copy exports need no operation bit.
# The backwards (8, 16, 32) also read the stream's saved window.
# abs and sgn are exact bit functions (an L1 loss and its backward).
UNARY_OUTPUTS = {"tanh": 1, "sigmoid": 2, "clamp": 4, "tanh_backward": 8, "sigmoid_backward": 16, "clamp_backward": 32,
                 "abs": 64, "sgn": 128, "channel_sum": 256, "log_sigmoid": 512, "channel_layout": 1024, "log_sigmoid_backward": 2048}
OUTPUTS = tuple(UNARY_OUTPUTS)

ENGINES = {
    "conv": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("zero_kernel_bf16", "matmul_window"),
                       ("prologue", "stats", "epilogue", *OUTPUTS)),
    "dense": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE,
                        ("dense_window_zero", "dense_window_mac", "dense_window_narrow")),
    "fold_worker": EngineSpec(ChunkKind.COPY, ChunkKind.COPY, ("dense_sample_fold",)),
    "sample_stream": EngineSpec(ChunkKind.COPY, ChunkKind.COPY, ("dense_sample_stream",)),
    # max_mask zeroes the output rows at padding pixels (dW reads them).
    "max": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("zero_kernel_bf16", "matmul_window", "max_mask"),
                      ("prologue",), "max"),
    # Sums and combines may carry statistics: the per-channel sums of a loss
    # reduction (mean), per 128-channel block (one or two planes). Their own fragment
    # (reduce): an image with sums and conv statistics but no mean keeps its
    # code (a whole-step image had 48 bytes left).
    "sum": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("materialize_half",), ("prologue", "reduce", *OUTPUTS, "divide", "bn_dx", "bn_bias")),
    "materialize": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("materialize_half",), ("prologue", *OUTPUTS, "divide")),
    # The sum loop with a per-source operation (multiply) and channel
    # broadcast. Its kernel also runs plain sums and materializations (zero
    # operations), so an image with it never links materialize_half too.
    "combine": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("combine_half",), ("prologue", "reduce", *OUTPUTS, "divide")),
    "coef": EngineSpec(ChunkKind.WINDOW, ChunkKind.COEFFICIENTS, ("coef_chunk",), body="coef"),
    # These older fallback engines include affine/activation internally and
    # use the same state initializer as the reusable input prologue.
    "phase": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("prologue_begin", "phase_unit"), body="phase"),
    "pool": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("prologue_begin", "pool_unit"), body="pool"),
    "copy": EngineSpec(ChunkKind.COPY, ChunkKind.COPY, ()),
}
FRAGMENT_KERNELS = {
    "prologue": ("prologue_begin", "prologue_window"),
    "stats": ("epilogue_begin", "epilogue_emit", "stats_group", "stats_begin"),
    "reduce": ("epilogue_begin", "epilogue_emit", "stats_group", "stats_begin"),
    "epilogue": ("epilogue_begin", "epilogue_emit", "epilogue_half"),
    **{name: ("window_output_control", "unary_export_part") for name in OUTPUTS},
    "log_sigmoid_backward": ("window_output_control", "unary_export_part", "unary_export_saved_input"),
    # divide: the prologue's exact x / c mode (an fp32 reciprocal as three bf16
    # pieces, conv3x3w_kernel.cc PRO_DIV), compiled only where a stage divides.
    "divide": ("prologue_begin", "prologue_window"),
    "bn_dx": ("bn_dx_tile",),
    "bn_bias": ("epilogue_begin", "epilogue_emit"),
}


# First match wins, as in the window scheduler. Layout pre-runs must name
# their own engine instead of inheriting the consuming graph stage's needs.
WINDOW_STREAM_MODES = (
    {"engine": "copy", "any": ("merge", "split", "fold", "unfold")},
    {"engine": "dense", "any": ("dense",)},
    {"engine": "fold_worker", "any": ("fold_worker",)},
    {"engine": "sample_stream", "any": ("sample_stream",)},
    {"engine": "coef", "any": ("coef",)},
    {"engine": "phase", "any": ("phase",)},
    {"engine": "pool", "any": ("pool",)},
    {"engine": "combine", "any": ("combine",)},
    {"engine": "sum", "any": ("add",)},
    {"engine": "materialize", "any": ("mat",)},
    {"engine": "max", "any": ("maxp",)},
    {"engine": "conv", "any": ()},
)
# A unary selector names an operation the stream's tag-7 packets may request
# (conv3x3w.stream_schedule exports), so the image must compile its fragment.
WINDOW_STREAM_ATTACHMENTS = {"prologue": "prologue", "stats": "stats", "reduce": "reduce", "epilogue": "epilogue",
                             **{name: name for name in UNARY_OUTPUTS}, "divide": "divide", "bn_dx": "bn_dx", "bn_bias": "bn_bias"}
WINDOW_STREAM_FIELDS = tuple(dict.fromkeys((*[field for mode in WINDOW_STREAM_MODES for field in mode["any"]],
                                          *WINDOW_STREAM_ATTACHMENTS.values())))


def window_stream_requirements(options):
    if set(options) != set(WINDOW_STREAM_FIELDS):
        raise ValueError("window stream requires every catalogue selector")
    if any(type(value) not in (int, bool) or value < 0 for value in options.values()):
        raise ValueError("window stream selectors must be nonnegative integers")
    engine = next(mode["engine"] for mode in WINDOW_STREAM_MODES
                  if not mode["any"] or any(options[field] for field in mode["any"]))
    fragments = tuple(name for name, field in WINDOW_STREAM_ATTACHMENTS.items() if options[field])
    return engine, fragments


@dataclass(frozen=True)
class ProgramSelection:
    engines: tuple[str, ...]
    fragments: tuple[str, ...]

    def __post_init__(self):
        if not self.engines or self.engines != tuple(e for e in ENGINES if e in self.engines):
            raise ValueError("engines must be unique and in catalogue order")
        if self.fragments != tuple(f for f in FRAGMENT_KERNELS if f in self.fragments):
            raise ValueError("fragments must be unique and in catalogue order")
        supported = {f for name in self.engines for f in ENGINES[name].fragments}
        if missing := set(self.fragments) - supported:
            raise ValueError(f"engines have no compatible attachment for {sorted(missing)}")

    @property
    def kernels(self):
        return frozenset(k for name in self.engines for k in ENGINES[name].kernels) | frozenset(
            k for name in self.fragments for k in FRAGMENT_KERNELS[name])

    @property
    def bodies(self):
        return frozenset(self.fragments) | frozenset(
            ENGINES[name].body for name in self.engines if ENGINES[name].body is not None)

    @property
    def output_mask(self):
        """Compiled unary export operations. Zero means no output controller."""
        return sum(UNARY_OUTPUTS[name] for name in self.fragments if name in UNARY_OUTPUTS)

    @property
    def identity(self):
        return "engines-" + "+".join(self.engines) + "--" + ("+".join(self.fragments) or "none")

    def require(self, engine, fragments=()):
        if (engine not in self.engines or not set(fragments) <= set(self.fragments)
                or not set(fragments) <= set(ENGINES[engine].fragments)):
            raise ValueError(f"{self.identity} cannot run {engine} with fragments {tuple(fragments)}")


def select_window_program(engines, program):
    """Empty engines keeps the existing shared-worker program contract."""
    if not engines:
        return None
    names = tuple(engines.split("+"))
    # base is the old default. On an explicit engine set it is not a reason
    # to pull activation-backward code into a sum or DMA-only program.
    if program == "base":
        requested = ("epilogue",) if "conv" in names else ()
    else:
        requested = () if program == "none" else tuple(program.split("+"))
    bodies = {ENGINES[e].body for e in names if e in ENGINES}
    attachments = tuple(f for f in requested if f not in bodies)
    return ProgramSelection(names, attachments)
