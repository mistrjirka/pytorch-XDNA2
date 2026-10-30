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


ENGINES = {
    "conv": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("zero_kernel_bf16", "matmul_window"),
                       ("prologue", "stats", "epilogue")),
    "max": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("zero_kernel_bf16", "matmul_window"),
                      ("prologue",), "max"),
    "sum": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("materialize_half",), ("prologue",)),
    "materialize": EngineSpec(ChunkKind.WINDOW, ChunkKind.TILE, ("materialize_half",), ("prologue",)),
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
    "epilogue": ("epilogue_begin", "epilogue_emit", "epilogue_half"),
}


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
