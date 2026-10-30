from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch


_ROOT = Path(__file__).resolve().parent
_INITIALIZED = False
_C = None


def _device_index(device=None, optional: bool = False) -> int:
    del optional
    if device is None:
        return 0
    if isinstance(device, int):
        index = device
    else:
        d = torch.device(device)
        if d.type != "xdna":
            raise ValueError(f"expected xdna device, got {d}")
        index = 0 if d.index is None else d.index
    if index != 0:
        raise ValueError("only xdna:0 is currently supported")
    return index


class _DeviceContext:
    """``with torch.xdna.device(i):`` -- torch.load and similar code enter it."""

    def __init__(self, device):
        self.index = _device_index(device)
        self.prev = 0

    def __enter__(self):
        self.prev = int(_C.current_device())
        _C.set_device(self.index)
        return self

    def __exit__(self, *exc):
        _C.set_device(self.prev)
        return False


class _XdnaDeviceModule:
    _utils = SimpleNamespace(_get_device_index=_device_index)
    device = _DeviceContext

    @staticmethod
    def is_available() -> bool:
        return bool(_C.is_available())

    @staticmethod
    def device_count() -> int:
        return int(_C.device_count())

    @staticmethod
    def current_device() -> int:
        return int(_C.current_device())

    @staticmethod
    def set_device(device) -> None:
        _C.set_device(_device_index(device))

    @staticmethod
    def synchronize(device=None) -> None:
        if device is not None:
            _device_index(device)
        _C.synchronize()

    @staticmethod
    def empty_cache() -> None:
        _C.empty_cache()

    @staticmethod
    def memory_stats() -> dict[str, int]:
        return dict(_C.allocator_stats())

    @staticmethod
    def get_amp_supported_dtype():
        return [torch.bfloat16, torch.float32]

    @staticmethod
    def _is_in_bad_fork() -> bool:
        return False

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        torch.random.default_generator.manual_seed(seed)


def _configure_default_allocator_budget() -> None:
    if "XDNA_BO_CACHE_MB" in os.environ:
        return
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        total_bytes = page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        total_bytes = 0

    # Full-frame training has a multi-GiB activation working set. A tiny cache
    # causes repeated XRT BO allocation/free on every batch. Keep at most 25%
    # of system RAM cached, capped at 8 GiB and floored at 512 MiB.
    if total_bytes > 0:
        budget_mb = total_bytes // 4 // (1024 * 1024)
        budget_mb = max(512, min(8192, int(budget_mb)))
    else:
        budget_mb = 512
    os.environ["XDNA_BO_CACHE_MB"] = str(budget_mb)


def _manifest(artifact_dir: Path) -> dict[str, str]:
    path = artifact_dir / "manifest.txt"
    if not path.is_file():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def _artifact_dir(env: str, default: str) -> Path:
    """A bundled artifact directory; `env` overrides it (to try other builds)."""
    return Path(os.environ.get(env) or _ROOT / "_artifacts" / default)


def _tile_m(artifact_dir: Path) -> int:
    """Tile M the artifact's streams were built with (manifest `tile=MxNxK`);
    the host pads the schedule to whole tiles."""
    return int(_manifest(artifact_dir).get("tile", "32x").split("x", 1)[0])


def _iron_python() -> str:
    """Python of an mlir-aie (IRON) environment, used to compile conv3x3w
    instruction streams on demand.  XDNA_IRON_PYTHON overrides; an empty
    value disables on-demand builds."""
    raw = os.environ.get("XDNA_IRON_PYTHON")
    if raw is not None:
        return raw
    for candidate in (
        _ROOT.parent.parent / "mlir-aie-env" / "bin" / "python",
        Path.home() / "mlir-aie-env" / "bin" / "python",
        Path.home() / "ironenv" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)
    return ""


def _configure_iron_family(name: str, configure, min_macs: int, *, program: str = "", stage: str = "") -> Path | None:
    """Configure an on-demand IRON family and hash all its source dependencies.

    `program`: the design whose shared program the family's streams run on
    (its sources, cache and xclbin); `stage` is that design's subcommand and
    the streams' file prefix.
    """
    import shlex
    from xdna_tools.design_sources import design_sources

    designs = _ROOT / "_designs"
    design = program or name
    sources = design_sources(designs, design)
    if not all(p.is_file() for p in sources):
        return None
    h = hashlib.sha256()
    for p in sources:
        h.update(p.read_bytes())
    from xdna_tools import toolchain
    from ._build import _cache_root
    env = design.upper()
    managed = False
    explicit = "XDNA_IRON_PYTHON" in os.environ
    cached = toolchain.managed_python() if not explicit else None
    python = str(cached) if cached else _iron_python()
    if cached:
        managed = True
    elif not python and not explicit:
        managed = True
        prepared = toolchain.automatic_python()
        python = str(prepared) if prepared else ""
    if managed:
        # Never mix programs built by a different compiler with these streams.
        h.update(toolchain.toolchain_id().encode())
    cache = Path(os.environ.get(f"XDNA_{env}_DIR") or _cache_root() / design / h.hexdigest()[:16])
    build_cmd = ""
    if python:
        if managed:
            runner = Path(toolchain.__file__).with_name("_run_iron.py")
            command = ["nice", "-n", "10", sys.executable, str(runner), "--python", python, str(sources[0])]
        else:
            command = ["nice", "-n", "10", str(Path(python).expanduser()), str(sources[0])]
        build_cmd = shlex.join(command)
    if not build_cmd and not (cache / f"{design}.xclbin").is_file():
        return None
    shared = {"program": f"{design}.xclbin", "prefix": stage} if program else {}
    configure(
        str(cache),
        build_cmd,
        int(os.environ.get(f"XDNA_{name.upper()}_MIN_MACS", str(min_macs))),
        os.environ.get("XDNA_CONV3X3W_SYNC_BUILD", "0") == "1",
        **shared,
    )
    return cache


def _program_code(cache: Path, family: str) -> dict[str, int]:
    """Linked code bytes per program of a family (its largest core), from the
    resource reports its builds wrote. Reports without stack and data
    placement (schema < 2) come from older builds and are not trusted."""
    code = {}
    for report in cache.glob(f"{family}*.resources.json"):
        stem = report.name[: -len(".resources.json")]
        name = "base" if stem == family else stem.removeprefix(f"{family}-")
        if name.startswith("engines-"):
            continue  # selected-engine images are not compatibility programs
        try:
            data = json.loads(report.read_text())
            if data.get("schema", 0) >= 2:
                code[name] = max(core["code_end"] for core in data["cores"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"{report}: unreadable resource report") from error
    return code


def _load_native():
    global _C
    if _C is not None:
        return _C
    from ._build import build_native
    _C = build_native()
    return _C

# Env vars whose features were removed (docs/MODES_AUDIT.md, verdict REMOVE).
# They are no longer read, so setting one silently does nothing; warn once.
_REMOVED_ENV_VARS = (
    "XDNA_ENABLE_FAST_DX584", "XDNA_FAST_DX584_ARTIFACT_DIR",
    "XDNA_ENABLE_EXPERIMENTAL_FULLFRAME_DW", "XDNA_FULLFRAME_DW_ARTIFACT_DIR",
    "XDNA_DEFER_CPU_DW", "XDNA_DEFER_CPU_DW_WINDOW", "XDNA_HOLD_CPU_DW",
    "XDNA_BO_ARENA_MB", "XDNA_TENSOR_BO_FLAG", "XDNA_LAZY_DECODER_VALUES",
    "XDNA_LAZY_DECODER_DW", "XDNA_ENABLE_PATCH_CONV", "XDNA_PATCH_CONV_ARTIFACT_DIR",
    "XDNA_CONV_OUTPUT_NCHW", "XDNA_FULLFRAME_TM",
)


def register_xdna_device() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return

    removed = [name for name in _REMOVED_ENV_VARS if name in os.environ]
    if removed:
        warnings.warn(
            f"{', '.join(removed)} no longer has an effect; "
            "see docs/MODES_AUDIT.md",
            RuntimeWarning,
            stacklevel=2,
        )

    from xdna_tools.diagnostics import require_runtime_dependencies
    require_runtime_dependencies()
    _configure_default_allocator_budget()

    _load_native()

    current = torch._C._get_privateuse1_backend_name()
    if current == "privateuseone":
        torch.utils.rename_privateuse1_backend("xdna")
    elif current != "xdna":
        raise RuntimeError(
            f"PrivateUse1 is already claimed by backend {current!r}; "
            "XDNA cannot coexist with another PrivateUse1 backend in one process."
        )

    # Autograd runs a non-CPU device's backward on its own worker thread, which
    # gets its own OpenMP pool; the forward pool's spinning threads then compete
    # with it (MLP train step 8.0 -> 3.8 ms, autograd hand-off ~90 us per
    # backward).  Run backward on the calling thread, as for CPU tensors.  The
    # setting is thread-local: it applies to the thread that registers the
    # device.  XDNA_AUTOGRAD_THREAD=1 keeps PyTorch's device thread.
    if os.environ.get("XDNA_AUTOGRAD_THREAD", "0") != "1":
        torch.autograd.set_multithreading_enabled(False)

    gemm = _ROOT / "_artifacts" / "train_gemm_64x32x96"
    if gemm.is_dir():
        _C.configure_gemm_family(
            str(gemm / "base.xclbin"),
            str(gemm / "fwd.bin"),
            str(gemm / "dx.bin"),
            str(gemm / "dw.bin"),
        )

    # General 3x3 conv family (BFP16 weights); XDNA_CONV3X3W=0 disables it.
    # Below ~20 MMAC host packing and dispatch cost more than the CPU conv; on
    # top of that floor, plan() runs a padded-work cost model (RGB input convs
    # stay on the CPU).  XDNA_CONV3X3W_FORCE=1 bypasses the model; see
    # XDNA_CONV3X3W_{NPU_OVERHEAD_MS,NPU_GMACS,HOST_GBS,CPU_GMACS}.
    # Before any family: the step planner dispatches every flush through it.
    from .planner_catalogue import catalogue
    _C.set_planner_catalogue(catalogue())
    if os.environ.get("XDNA_CONV3X3W", "1") == "1":
        conv_cache = _configure_iron_family("conv3x3w", _C.configure_conv3x3w, 20_000_000)
        if conv_cache is not None:
            _C.set_program_code(_program_code(conv_cache, "conv3x3w"))
        # Its weight gradient (BFP16 operands, fp32 sums), deferred to the
        # optimizer.  Smaller dWs stay on the CPU, where they overlap the NPU dX
        # chain for free; XDNA_CONV3X3W_DW=0 keeps every dW on the CPU.  The NPU
        # dW pays a program switch: a 1e9 floor made B31 128->128 16x16 (1.2
        # GMAC), B7 128->128 36x36 (1.3 GMAC) and similar 20-45 % slower per
        # step.  2e9 (was 3e9): a CPU dW also reads dY as NCHW, which ends the
        # NPU row layout chain; lab04's 16x16 trunk (2.4 GMAC) is 20 % faster
        # with its dW on the NPU (docs/fusion-analysis.md stage 6).
        if os.environ.get("XDNA_CONV3X3W_DW", "1") == "1":
            _configure_iron_family("conv3x3w_dw", _C.configure_conv3x3w_dw, 2_000_000_000,
                                   program="weight_update", stage="dw")
        # The optimizer engine (plan step 5): Adam / AdamW of eligible 3x3
        # conv weights with their state on the NPU.  It shares one program
        # with the dW, so a step's dW passes and Adam need no switch.
        _configure_iron_family("adam", _C.configure_adam, 0, program="weight_update", stage="adam")

    # Full-frame (B4, 584x564) families.  Each has a kill switch for A/B runs and
    # an artifact-directory override.  Weights stay resident in the "fast" q4
    # programs (res146 forward, decoder dX); the strix_b4 program supplies the
    # 292/584 forwards.
    if os.environ.get("XDNA_ENABLE_EXPERIMENTAL_FULLFRAME_CONV", "1") == "1":
        full = _artifact_dir("XDNA_FULLFRAME_ARTIFACT_DIR", "fullframe_strix_b4_m96")
        fwd292, fwd584 = full / "fwd292.bin", full / "fwd584.bin"
        if (full / "final.xclbin").is_file() and (fwd292.is_file() or fwd584.is_file()):
            _C.configure_fullframe_conv_family(
                str(full / "final.xclbin"),
                str(fwd292) if fwd292.is_file() else "",
                str(fwd584) if fwd584.is_file() else "",
                _tile_m(full),
            )

    if os.environ.get("XDNA_ENABLE_FAST_FULLFRAME", "1") == "1":
        fast = _artifact_dir("XDNA_FAST_FULLFRAME_ARTIFACT_DIR", "fullframe_q4_resident_k1152_m96")
        dx292 = fast / "dx292.bin"
        if all((fast / n).is_file() for n in ("final.xclbin", "res146.bin", "dx584s73.bin")):
            _C.configure_fast_fullframe_family(
                str(fast / "final.xclbin"),
                str(fast / "res146.bin"),
                str(dx292) if dx292.is_file() else "",
                str(fast / "dx584s73.bin"),
                _tile_m(fast),
            )

    if os.environ.get("XDNA_ENABLE_FAST_CONV11", "1") == "1":
        conv11 = _artifact_dir("XDNA_FAST_CONV11_ARTIFACT_DIR", "conv11_dx_q4_resident_k576_m96")
        if all((conv11 / n).is_file() for n in ("final.xclbin", "dx584c64.bin")):
            _C.configure_fast_conv11_dx(
                str(conv11 / "final.xclbin"),
                str(conv11 / "dx584c64.bin"),
                128,
                _tile_m(conv11),
            )

    if not hasattr(torch, "xdna"):
        torch._register_device_module("xdna", _XdnaDeviceModule)

    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True,
        for_module=True,
        for_storage=False,
    )
    # torch.autocast("xdna") with no dtype would otherwise pick float16, which
    # this backend does not support (get_amp_supported_dtype), and silently
    # disable itself.  An explicit dtype= still takes precedence.
    torch.set_autocast_dtype("xdna", torch.bfloat16)
    _install_scoped_param_swap()
    if os.environ.get("XDNA_CPU_ISLANDS", "1") == "1":
        from . import cpu_islands

        cpu_islands.install()
    _start_build_wait()      # before the autotuner: its step timing excludes the wait
    _start_npu_mode_selection()
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    register_optimizer_step_post_hook(_bump_fused_param_versions)
    if os.environ.get("XDNA_FUSED_OPTIMIZER", "1") == "1":
        register_optimizer_step_pre_hook(_prefer_fused_optimizer)
    _INITIALIZED = True


class _SwapModuleParams:
    """Use torch.utils.swap_tensors while a module moves to XDNA.

    PyTorch keeps Parameter identity in Module.to() only for backends it
    considers shallow-copy compatible (CPU, CUDA, MPS, HIP, XPU, ...), not for
    PrivateUse1: model.to("xdna") would create new Parameter objects, and an
    optimizer built before the move would keep updating the old CPU tensors.
    Swapping keeps the same objects.  It is enabled only for conversions to
    XDNA, so other modules keep PyTorch's default behaviour (swapping fails on
    parameters that have weak references, e.g. after LSTM.load_state_dict).
    """

    def __enter__(self):
        self.prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)

    def __exit__(self, *exc):
        torch.__future__.set_swap_module_params_on_conversion(self.prev)


def _install_scoped_param_swap() -> None:
    import functools

    module = torch.nn.Module
    if getattr(module.to, "_xdna_scoped_swap", False):
        return

    def is_xdna(device) -> bool:
        return device is not None and torch.device(device).type == "xdna"

    def scoped(fn, targets_xdna):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if not targets_xdna(*args, **kwargs):
                return fn(self, *args, **kwargs)
            with _SwapModuleParams():
                return fn(self, *args, **kwargs)

        wrapper._xdna_scoped_swap = True
        return wrapper

    def to_targets(*args, **kwargs):
        try:
            device = torch._C._nn._parse_to(*args, **kwargs)[0]
        except Exception:
            return False  # let Module.to raise its own error
        return is_xdna(device)

    module.to = scoped(module.to, to_targets)
    module.to_empty = scoped(module.to_empty, lambda *, device=None, **k: is_xdna(device))
    module.xdna = scoped(module.xdna, lambda *a, **k: True)


def _prefer_fused_optimizer(optimizer, args, kwargs) -> None:
    """Default XDNA optimizers to PyTorch's fused CPU kernels.

    PyTorch picks the `foreach` implementation by default for a PrivateUse1
    device, i.e. ~10 list ops per step that each run as a CPU fallback; the
    fused kernel (one pass per parameter, numerically the same update) is
    supported on XDNA storage through the CPU fallback (model zoo MLP
    4.4 -> 3.6 ms per step).  Only param groups that left both `fused` and
    `foreach` unset, contain only XDNA parameters and have no optimizer state
    yet are changed, so it happens before the first step or not at all.
    XDNA_FUSED_OPTIMIZER=0 disables it.
    """
    if getattr(optimizer, "_xdna_fused_checked", False):
        return
    optimizer._xdna_fused_checked = True
    for group in optimizer.param_groups:
        if (
            "fused" not in group
            or group.get("fused") is not None
            or group.get("foreach") is not None
            or group.get("differentiable")
        ):
            continue
        params = group["params"]
        if params and all(
            p.device.type == "xdna" and p.is_floating_point() and not optimizer.state.get(p)
            for p in params
        ):
            group["fused"] = True


def _bump_fused_param_versions(optimizer, args, kwargs) -> None:
    """Mark XDNA parameters updated by a fused optimizer step as modified.

    The fused kernels (`_fused_adam_` and friends) write the parameters through
    the CPU fallback without bumping their autograd version counters.  The NPU
    convolution weight cache keys on that counter, so without this every NPU
    conv kept using the weights it first saw while the optimizer moved on.
    """
    for group in optimizer.param_groups:
        if not group.get("fused"):
            continue
        params = [p for p in group["params"] if p.device.type == "xdna"]
        if params:
            torch.autograd.graph.increment_version(params)


# --------------------------------------------------------------------------
# Kernel builds: pause training at a step boundary until they are done.
# --------------------------------------------------------------------------

def wait_for_builds(timeout: float | None = None) -> bool:
    """Block until the NPU kernel programs requested so far are compiled.

    Programs are compiled in the background the first time a shape is seen
    (first run after an install or update; cached on disk afterwards).  Until
    one exists that convolution runs on the CPU.  Prints progress to stderr
    (prefix "torch-xdna2:") and returns True when nothing is pending, or False
    if `timeout` seconds passed first (builds keep running).
    """
    import time

    register_xdna_device()
    if _C.iron_builds_pending() == 0:
        return True
    _C.iron_builds_announce()
    print("torch-xdna2: pausing training until the NPU kernel programs are ready "
          "(XDNA_WAIT_FOR_BUILDS=0 keeps training on the CPU meanwhile).",
          file=sys.stderr, flush=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    # Short slices keep Ctrl-C responsive (the native wait does not see signals).
    while _C.iron_wait_builds(0.25) > 0:
        if deadline is not None and time.monotonic() >= deadline:
            return False
    return True


class _BuildWaiter:
    """Optimizer post-hook: if kernel builds are pending, wait for them.

    The first training step discovers the convolution shapes (and runs them on
    the CPU, no stream existing yet); here, at its end, training pauses until
    every program is compiled, so all later steps run on the NPU.  Shapes that
    first appear later are handled the same way at the next step boundary.
    """

    def __init__(self, max_wait: float) -> None:
        self.max_wait = max_wait

    def __call__(self, optimizer, args, kwargs) -> None:
        if _C.iron_builds_pending() == 0:
            return
        if not any(p.device.type == "xdna" for g in optimizer.param_groups for p in g["params"]):
            return
        if not wait_for_builds(self.max_wait):
            print(f"torch-xdna2: still compiling after {self.max_wait:.0f} s; training continues "
                  "on the CPU until the programs are ready.", file=sys.stderr, flush=True)
        # The step that just ended includes the wait, and the steps before it
        # ran without the new programs: the autotuner must not time either.
        if _AUTOTUNER is not None and _AUTOTUNER.active:
            _AUTOTUNER._restart()


def _start_build_wait() -> None:
    """XDNA_WAIT_FOR_BUILDS=0 restores non-blocking builds (CPU fallback until
    ready); XDNA_WAIT_FOR_BUILDS_MAX_S (default 3600) caps one wait."""
    if os.environ.get("XDNA_WAIT_FOR_BUILDS", "1") == "0":
        return
    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(
        _BuildWaiter(float(os.environ.get("XDNA_WAIT_FOR_BUILDS_MAX_S", "3600"))))


# --------------------------------------------------------------------------
# Step autotuner: which NPU paths pay off for this model.
# --------------------------------------------------------------------------

NPU_MODES = {2: "all NPU paths", 1: "NPU without weight gradients", 0: "CPU only"}


class _PlacementTuner:
    """Re-judges the convolution shapes that the per-call timing put on the
    CPU, on whole-step time.

    The per-call timing (XDNA_CONV3X3W_MEASURE) compares one conv call on each
    side.  It cannot see what a CPU result costs the ops around it: an NPU
    consumer packs it, and an NPU producer's rows are unpacked for it.  So
    after the mode is chosen, each CPU shape runs on the NPU for a while, in
    ABBA blocks (NPU, CPU, CPU, NPU) of one transition step plus `steps`
    timed steps, and stays there if the median step is faster by `tolerance`.
    TODO: shapes, not call sites: two convs of one shape (lab04's stem and
    VGG's first conv) move together.  Revisit when a placement key per call
    site exists (stage 10 program bricks).
    """

    def __init__(self, steps: int, tolerance: float) -> None:
        self.steps, self.tolerance = steps, tolerance
        self.keys = [p["key"] for p in _C.conv_placements() if not p["npu"]]
        self.result: list[dict] = []
        self._next_key()

    @property
    def done(self) -> bool:
        return self.key is None

    def _next_key(self) -> None:
        self.key = self.keys.pop(0) if self.keys else None
        self.restart()

    def restart(self) -> None:
        """Drop this shape's measurements (a kernel build was pending)."""
        self.order = ["npu", "cpu", "cpu", "npu"]
        self.phase, self.skip, self.timed = 0, 1, 0
        self.samples: dict[str, list[float]] = {"npu": [], "cpu": []}
        if self.key is not None:
            _C.set_conv_placement_of(self.key, True)

    def step(self, ms: float) -> None:
        import statistics

        if self.skip > 0:
            self.skip -= 1
            return
        self.samples[self.order[self.phase]].append(ms)
        self.timed += 1
        if self.timed < self.steps:
            return
        self.phase, self.timed, self.skip = self.phase + 1, 0, 1
        if self.phase < len(self.order):
            _C.set_conv_placement_of(self.key, self.order[self.phase] == "npu")
            return
        med = {k: statistics.median(v) for k, v in self.samples.items()}
        npu = med["npu"] < med["cpu"] * (1.0 - self.tolerance)
        _C.set_conv_placement_of(self.key, npu)
        self.result.append({"key": self.key, "npu": npu, "step_ms": med})
        self._next_key()


class _StepAutotuner:
    """Times real training steps under each NPU mode and keeps the fastest.

    The per-op cost models decide shape by shape, but they cannot see costs
    that are paid once per step: NPU weight gradients run from a second
    xclbin, so a step that uses both pays two ~2.6 ms context switches, and a
    model with only a few NPU-friendly convolutions (UNet in the model zoo:
    67 ms with NPU convs, 50 ms without, 56 ms on CPU) loses overall.  Like
    cudnn.benchmark, this measures instead: steps are the intervals between
    calls of the first optimizer's step().  After `warmup` steps (and once
    pending kernel builds are done) the modes run in blocks of one transition
    step plus `steps` timed steps, in ABBA order (2 1 0 0 1 2, `rounds` times)
    so that drift (heat, background load) does not favour one mode; an NPU mode
    must beat CPU-only by `tolerance`.  While a kernel build is pending every
    mode runs the CPU path for the affected convolutions and costs the same, so
    the schedule does not advance then: any measurement is dropped, the mode
    stays at 2, and timing restarts once the builds are done.  Otherwise a
    fresh install would settle on CPU only.

    A mode whose timed step is over `drop_factor` times the best median of
    another mode leaves the schedule at once: the full ABBA schedule spent
    about 12 steps at 1.7-2.4x the step time on lab04, where modes 0 and 1
    lose by far.  The factor is above single-step laptop noise (outliers of
    about 1.4x), so close calls (UNet: 1.34x) still get the full measurement.
    """

    def __init__(self, warmup: int, steps: int, rounds: int, tolerance: float,
                 drop_factor: float = 1.5, placement_tolerance: float = 0.01) -> None:
        self.warmup, self.steps, self.tolerance = warmup, steps, tolerance
        self.placement_tolerance = placement_tolerance
        self.placement: _PlacementTuner | None = None
        self.drop_factor = drop_factor
        self.optimizer_id = None
        self.last = None
        self.seen = 0
        self.rounds = rounds
        self.order = [2, 1, 0, 0, 1, 2] * rounds
        self.phase = 0          # index into order while measuring
        self.skip = 1           # transition steps left in this block
        self.timed = 0          # timed steps in this block
        self.samples: dict[int, list[float]] = {m: [] for m in (2, 1, 0)}
        self.dropped: set[int] = set()  # modes that lost by more than drop_factor
        self.result: dict | None = None
        self.active = True

    def __call__(self, optimizer, args, kwargs) -> None:
        import time

        # The hook stays registered once done: removing it from inside a step
        # mutates the post-hook dict PyTorch is iterating over.
        if not self.active:
            return
        if self.optimizer_id is None:
            # Time the first optimizer that trains XDNA parameters; a CPU
            # model's optimizer in the same process says nothing about NPU modes.
            if not any(p.device.type == "xdna" for g in optimizer.param_groups for p in g["params"]):
                return
            self.optimizer_id = id(optimizer)
        if id(optimizer) != self.optimizer_id:
            return
        now = time.perf_counter()
        last, self.last = self.last, now
        self.seen += 1
        if last is None:
            return
        if self.placement is not None:
            if _C.iron_builds_pending() > 0:
                self.placement.restart()
            else:
                self.placement.step((now - last) * 1e3)
            if self.placement.done:
                self._finish()
            return
        if _C.iron_builds_pending() > 0:
            self._restart()
            return
        if self.seen <= self.warmup:
            return
        if self.skip > 0:
            self.skip -= 1
            return
        mode = self.order[self.phase]
        self.samples[mode].append((now - last) * 1e3)
        self.timed += 1
        if self._clearly_slower(mode):
            self.dropped.add(mode)
            self.order = self.order[:self.phase + 1] + [m for m in self.order[self.phase + 1:] if m != mode]
            self.timed = self.steps
        if self.timed < self.steps:
            return
        self.phase += 1
        self.timed = 0
        if len(self.dropped) == len(self.samples) - 1:
            # One candidate left: its remaining blocks cannot change the choice.
            self.phase = len(self.order)
        if self.phase < len(self.order):
            _C.set_npu_mode(self.order[self.phase])
            self.skip = 1
            return
        self._decide()

    def _clearly_slower(self, mode: int) -> bool:
        import statistics

        others = [statistics.median(v) for m, v in self.samples.items() if m != mode and v]
        return bool(others) and self.samples[mode][-1] > self.drop_factor * min(others)

    def _restart(self) -> None:
        """Drop the measurements so far; run in mode 2 until builds are done."""
        self.samples = {m: [] for m in (2, 1, 0)}
        self.dropped = set()
        self.order = [2, 1, 0, 0, 1, 2] * self.rounds
        self.phase, self.timed, self.skip = 0, 0, 1
        _C.set_npu_mode(self.order[0])

    def _decide(self) -> None:
        import statistics

        med = {m: statistics.median(v) for m, v in self.samples.items()}
        best = min((1, 2), key=lambda m: med[m])
        if med[best] > med[0] * (1.0 - self.tolerance):
            best = 0
        _C.set_npu_mode(best)
        self.mode_result = {"mode": best, "step_ms": med, "samples": self.samples}
        if os.environ.get("XDNA_AUTOTUNE_VERBOSE", "0") == "1":
            times = ", ".join(f"{NPU_MODES[m]} {med[m]:.1f}" for m in (2, 1, 0))
            print(f"xdna: using {NPU_MODES[best]} (median step ms: {times})",
                  file=sys.stderr, flush=True)
        self.placement = _PlacementTuner(self.steps, self.placement_tolerance) if best else None
        if self.placement is None or self.placement.done:
            self._finish()

    def _finish(self) -> None:
        placements = self.placement.result if self.placement else []
        self.result = {**self.mode_result, "placements": placements}
        self.placement = None
        self.active = False
        if os.environ.get("XDNA_AUTOTUNE_VERBOSE", "0") == "1":
            for r in placements:
                med = r["step_ms"]
                print(f"xdna: conv {r['key']} on {'NPU' if r['npu'] else 'CPU'} "
                      f"(median step ms: NPU {med['npu']:.1f}, CPU {med['cpu']:.1f})",
                      file=sys.stderr, flush=True)


_AUTOTUNER: _StepAutotuner | None = None


def _start_npu_mode_selection() -> None:
    """XDNA_NPU_MODE=0/1/2 fixes the mode; XDNA_AUTOTUNE=0 keeps mode 2
    (all NPU paths, per-op cost models only) without measuring."""
    global _AUTOTUNER
    forced = os.environ.get("XDNA_NPU_MODE")
    if forced is not None:
        _C.set_npu_mode(int(forced))
        return
    if os.environ.get("XDNA_AUTOTUNE", "1") != "1":
        return
    _AUTOTUNER = _StepAutotuner(
        warmup=int(os.environ.get("XDNA_AUTOTUNE_WARMUP", "3")),
        steps=int(os.environ.get("XDNA_AUTOTUNE_STEPS", "2")),
        rounds=int(os.environ.get("XDNA_AUTOTUNE_ROUNDS", "1")),
        tolerance=float(os.environ.get("XDNA_AUTOTUNE_TOLERANCE", "0.03")),
    )
    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(_AUTOTUNER)


def autotune_result() -> dict | None:
    """The step autotuner's choice once it has finished, else None:
    {"mode": 0|1|2, "step_ms": {mode: median step ms}, "placements": [{"key":
    conv shape, "npu": bool, "step_ms": {"npu"|"cpu": median}}]}."""
    return None if _AUTOTUNER is None else _AUTOTUNER.result


def set_npu_mode(mode: int) -> None:
    """2: all NPU paths, 1: no NPU weight gradients, 0: CPU only.  Stops the
    step autotuner."""
    register_xdna_device()
    if _AUTOTUNER is not None:
        _AUTOTUNER.active = False
    _C.set_npu_mode(int(mode))


def npu_mode() -> int:
    register_xdna_device()
    return _C.npu_mode()


def try_register_xdna_device() -> bool:
    """Register the device if possible (called on import).  On failure, warn
    with the cause: otherwise the first sign is a confusing
    "No module named 'torch.xdna'" much later."""
    try:
        register_xdna_device()
    except (ImportError, RuntimeError, OSError) as e:
        import warnings

        warnings.warn(f"xdna_train: XDNA device not registered: {type(e).__name__}: {e}",
                      RuntimeWarning, stacklevel=2)
        return False
    return True


def is_available() -> bool:
    try:
        register_xdna_device()
    except (ImportError, RuntimeError, OSError):
        return False
    return _XdnaDeviceModule.is_available()


def synchronize(device=None) -> None:
    register_xdna_device()
    _XdnaDeviceModule.synchronize(device)


def empty_cache() -> None:
    register_xdna_device()
    _C.empty_cache()


def allocator_stats() -> dict[str, int]:
    register_xdna_device()
    return dict(_C.allocator_stats())


class lazy_graph_capture:
    """The lazy graph's (default; off with XDNA_LAZY_GRAPH=0) nodes that run inside the block,
    in run order, as dicts for the step 4 planner: {"op", "seq", "args",
    "w" (written arg indices), "out"}.  A tensor is {"s": storage id, "sh",
    "st", "o", "dt", "x": on xdna}; a fresh output gets a new storage id, so a
    reader of id s depends on the last node that output or wrote s.  Make the
    nodes run inside the block (e.g. loss.item()).

        with xdna_train.lazy_graph_capture() as nodes:
            ...one training step...
    """

    def __enter__(self) -> list[dict]:
        register_xdna_device()
        self.nodes: list[dict] = []
        _C.lazy_graph_capture_begin()
        return self.nodes

    def __exit__(self, *exc) -> None:
        self.nodes.extend(json.loads(_C.lazy_graph_capture_end()))


def lazy_graph_stats() -> dict[str, dict[str, int]]:
    """Lazy graph (default; off with XDNA_LAZY_GRAPH=0) per-op counters, collected with
    XDNA_PROFILE_MAPPED_CPU=1: "eager" = ops that ran at once (reason in
    brackets), "flush" = eager ops that had to run recorded ops first.
    Cleared by reset_mapped_cpu_stats()."""
    register_xdna_device()
    return {k: dict(v) for k, v in dict(_C.lazy_graph_stats()).items()}


def async_dw_stats() -> dict:
    """State of the early weight-gradient launch: kicks of the helper thread,
    jobs it started, and the learned NPU dX calls per step (0 until two steps agree)."""
    register_xdna_device()
    return dict(_C.async_dw_stats())


def reset_mapped_cpu_stats() -> None:
    """Reset profiling counters for XDNA handlers that execute on mapped CPU storage."""
    _C.reset_mapped_cpu_stats()


def mapped_cpu_stats() -> dict[str, dict[str, float | int]]:
    """Return profiling counters for mapped-CPU XDNA handlers."""
    return {
        str(name): {
            "calls": int(value["calls"]),
            "total_ms": float(value["total_ms"]),
            "avg_ms": float(value["avg_ms"]),
        }
        for name, value in dict(_C.mapped_cpu_stats()).items()
    }


def reset_fallback_stats() -> None:
    register_xdna_device()
    _C.reset_fallback_stats()


def fallback_stats() -> dict[str, dict[str, float | int]]:
    register_xdna_device()
    return {
        str(name): dict(value)
        for name, value in dict(_C.fallback_stats()).items()
    }


def native_library_path() -> Path:
    register_xdna_device()
    return Path(_C.__file__).resolve()


def cpu_mm(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    register_xdna_device()
    return _C.cpu_mm(lhs, rhs)


def bo_handle(tensor: torch.Tensor) -> int:
    register_xdna_device()
    return int(_C.bo_handle(tensor))


def is_xrt_backed(tensor: torch.Tensor) -> bool:
    register_xdna_device()
    return bool(_C.is_xrt_backed(tensor))


def prepare_device_read(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.prepare_device_read(tensor)


def prepare_host_read(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.prepare_host_read(tensor)


def mark_device_dirty(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.mark_device_dirty(tensor)


def mark_host_dirty(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.mark_host_dirty(tensor)


def coherency_state(tensor: torch.Tensor) -> int:
    register_xdna_device()
    return int(_C.coherency_state(tensor))


def sync_to_device(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.sync_to_device(tensor)


def sync_from_device(tensor: torch.Tensor) -> None:
    register_xdna_device()
    _C.sync_from_device(tensor)
