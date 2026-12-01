"""Program placement and dispatch for engines on the broadcast/split profile."""
from dataclasses import asdict, dataclass, replace
from enum import Enum
import hashlib
import json
import re
from typing import Callable

from stage_storage import StageStorage, StorageOverflow, StoragePlan, plan_stage_storage, require_integer
from program_catalogue import PROFILE, STREAM_ABI, ResourceConflict


@dataclass(frozen=True)
class ProgramStream:
    key: str
    argument_types: tuple
    emit: Callable


@dataclass(frozen=True)
class PreparedEngine:
    kernels: tuple
    bind_core: Callable
    # Generation-time handles a stream needs, such as locks bind_core creates.
    # bind_core may fill the mapping, so read it only after emit_program.
    resources: dict | None = None


@dataclass(frozen=True)
class ImageEngine:
    name: str
    variant: str
    core: StageStorage
    memory: StageStorage
    persistent_bytes: int
    parameter_words: int
    input_depth: int
    prepare: Callable

    def __post_init__(self):
        if not self.name or not self.variant or self.core.name != self.name or self.memory.name != self.name:
            raise ValueError("an image engine needs one named core/memory layout and variant")
        require_integer(self.persistent_bytes, "engine persistent bytes", minimum=0)
        require_integer(self.parameter_words, "engine parameter words", minimum=0)
        require_integer(self.input_depth, "engine input depth")
        if self.input_depth > 15:
            raise ValueError("input row parts exceed the lock counter")
        if self.parameter_words > 64:
            raise ValueError("the profile supports at most 64 engine RTP words before dispatch")


class MemoryKind(Enum):
    CORE = "core"
    TILE = "memory_tile"


@dataclass(frozen=True)
class ProgramMemoryConflict:
    memory: MemoryKind
    overflow: StorageOverflow


@dataclass(frozen=True)
class ProgramPlacement:
    engines: tuple[ImageEngine, ...]
    core: StoragePlan
    memory: StoragePlan
    selector: int

    @property
    def parameter_count(self):
        return self.selector + 1

    @property
    def identity(self):
        contract = {
            "profile": PROFILE,
            "engines": [(e.name, e.variant, e.parameter_words, e.input_depth) for e in self.engines],
            "core": asdict(self.core), "memory": asdict(self.memory), "selector": self.selector,
        }
        encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"),
                             default=lambda value: value.value).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]


def place_program(engines, *, stack_bytes=None):
    engines = tuple(engines)
    if not engines or len({e.name for e in engines}) != len(engines):
        raise ValueError("a program needs uniquely named engines")
    # The selector is a nonnegative int32 one-hot mask. Decode its bits into
    # int32 loop counts, never sign-extend an i1 comparison into a loop bound.
    if len(engines) > 31:
        raise ValueError("the profile supports at most 31 dispatch bits")
    selector = max(e.parameter_words for e in engines)
    persistent = max(32 + 4 * (selector + 1), *(e.persistent_bytes for e in engines))
    if stack_bytes is not None:
        require_integer(stack_bytes, "program stack bytes")
    core = plan_stage_storage(tuple(replace(e.core, stack_bytes=stack_bytes) if stack_bytes is not None else e.core
                                    for e in engines), persistent_bytes=persistent)
    if isinstance(core, StorageOverflow):
        return ProgramMemoryConflict(MemoryKind.CORE, core)
    from broadcast_split_dataflow import DMA_ZERO_BYTES
    zero_bytes=DMA_ZERO_BYTES if any(e.name=='halfword_copy' for e in engines) else 0
    memory = plan_stage_storage(tuple(e.memory for e in engines), persistent_bytes=0, capacity_bytes=524288-zero_bytes)
    if isinstance(memory, StorageOverflow):
        return ProgramMemoryConflict(MemoryKind.TILE, memory)
    return ProgramPlacement(engines, core, memory, selector)


@dataclass(frozen=True)
class ProgramImage:
    placement: ProgramPlacement
    array: object
    kernels: tuple
    completed: dict
    resources: dict | None = None

    def engine_resources(self, name):
        return (self.resources or {}).get(name, {})

    def complete_stage(self, name, dma, target, offset, *, element_bytes, upstream=()):
        from stage_barriers import worker_completion

        tasks, drains = worker_completion(dma, self.array, self.placement.core.stage(name),
                                           self.placement.memory.stage(name), self.completed,
                                           target, offset, element_bytes=element_bytes)
        dma.start(*tasks)
        dma.retire_drained([*upstream, *tasks], drains)

    def select_engine(self, name, *, active=lambda column, row: True):
        from aie.dialects.aiex import npu_write32
        from broadcast_split_dataflow import lock_value_address

        index = next(i for i, e in enumerate(self.placement.engines) if e.name == name)
        engine = self.placement.engines[index]
        for column, cores in enumerate(self.array.cores):
            npu_write32(address=lock_value_address(column, 1, 0), value=4 * engine.input_depth)
            for row, binding in enumerate(cores):
                # Selector zero skips arithmetic, not dispatch or the done lock.
                binding.parameters[self.placement.selector] = (1 << index) if active(column, row) else 0
                npu_write32(address=lock_value_address(column, row + 2, 0), value=engine.input_depth)


def emit_program(placement):
    from aie.dialects.aie import LockAction, WireBundle, core, flow, lock, use_lock
    from aie.iron.controlflow import range_
    from aie.dialects.arith import andi, shrui
    from aie.extras.dialects.arith import constant
    from broadcast_split_dataflow import create_broadcast_split_array

    # These are proposals. The caller must verify linked code, data and stack
    # before publishing an image. Placement alone is not a resource proof.
    array = create_broadcast_split_array(placement.core, placement.memory, input_depth=2, second_depth=2,
                                         output_depth=1, parameter_count=placement.parameter_count,
                                         dma_zero=any(e.name=='halfword_copy' for e in placement.engines),
                                         depthwise_partials=any(e.name=='depthwise_dw' for e in placement.engines))
    if any(f.frame.name in ('epi_b', 'sigmoid_b') for layout in placement.memory.stages for f in layout.frames):
        from dataclasses import replace
        first = array.memory[0]
        locks = tuple(lock(first.tile, lock_id=i, init=0) for i in (12, 13, 14, 15))
        array = replace(array, memory=(replace(first, locks=first.locks + locks), *array.memory[1:]))
    for column in range(8):
        flow(array.memory[column].tile, WireBundle.DMA, 3, array.shims[column], WireBundle.DMA, 1)
    from kernel_declarations import shared_kernel_scope

    with shared_kernel_scope():
        prepared = tuple(e.prepare() for e in placement.engines)
    kernels = tuple(dict.fromkeys(kernel for engine in prepared for kernel in engine.kernels))
    completed = {}
    for column, cores in enumerate(array.cores):
        for row, binding in enumerate(cores):
            done = lock(binding.tile, lock_id=7, init=0)
            completed[column, row] = done
            bodies = tuple(engine.bind_core(binding, placement, column, row, done) for engine in prepared)

            @core(binding.tile, stack_size=placement.core.stack_bytes)
            def body():
                for _ in range_(0xFFFFFFFF):
                    use_lock(binding.locks[6], LockAction.AcquireGreaterEqual, value=1)
                    selected = binding.parameters[placement.selector]
                    for index, emit in enumerate(bodies):
                        for _ in range_(andi(shrui(selected, constant(index)), constant(1))):
                            emit()
                    use_lock(done, LockAction.Release, value=1)
    resources = {e.name: p.resources or {} for e, p in zip(placement.engines, prepared)}
    return ProgramImage(placement, array, kernels, completed, resources)


def program_source_identity():
    from pathlib import Path
    from xdna_tools.design_sources import program_source_identity as identity

    return identity(Path(__file__).parent)


def _link_data_overflows(error):
    diagnostic = re.compile(r"ld\.lld: error: section '(\.data|\.bss)' will not fit in region 'data': overflowed by ([1-9][0-9]*) bytes")
    overflows = [(match[1], int(match[2])) for match in diagnostic.finditer(str(error))]
    if not overflows:
        return None
    # Parallel clang/aiecc wrappers write these phrases in separate pieces.
    # Recognize their vocabulary, not a fabricated complete line. Any other
    # diagnostic text stays an ordinary build error.
    remaining = diagnostic.sub("", str(error))
    for phrase in ("[aiecc] Compilation failed with exit code 1:",
                   "ld.lld command failed with exit code 1 (use -v to see invocation)",
                   "Error: Command failed with exit code ", "Error linking ELF file", "Compilation failed", "clang", "error:"):
        remaining = remaining.replace(phrase, "")
    if re.fullmatch(r"[\s:1]*", remaining) is None:
        return None
    return overflows


def verified_link_data_overflow(project, error, measured, budget):
    """Recognize a final-stack link failure, not an estimated storage limit."""
    from pathlib import Path
    from program_resources import data_placement
    from stage_storage import align_up

    if measured is None or budget != align_up(measured.required_stack, 64) or budget <= 64:
        return None
    overflows = _link_data_overflows(error)
    if not overflows:
        return None
    project = Path(project)
    expected = {(column, row) for column in range(8) for row in range(2, 6)}
    if len(measured.cores) != 32 or {(c.column, c.row) for c in measured.cores} != expected:
        return None
    scripts = {p.name for p in project.glob("main_core_*_*.ld.script")}
    if not scripts or not scripts <= {f"main_core_{c}_{r}.ld.script" for c, r in expected}:
        return None
    # A rejected core is enough to prove a conflict. aiecc can cancel the
    # remaining cores before it emits their final scripts. The measured probe
    # must still cover the complete array, and every attempted final core must
    # have a matching object and the actual own-memory region below.
    hashes = {}
    try:
        for name in sorted(scripts):
            path = project / name
            script = path.read_text()
            region = re.findall(r"\bdata\s*\(!RX\)\s*:\s*ORIGIN\s*=\s*(0x[0-9a-fA-F]+|[0-9]+),\s*LENGTH\s*=\s*(0x[0-9a-fA-F]+|[0-9]+)", script)
            if len(region) != 1:
                return None
            origin, length = (int(v, 0) for v in region[0])
            placement = data_placement(script, ())
            if (origin < 0x70000 or length <= 0 or origin + length != 0x80000 or
                    placement.regions["stack"] != [0, budget] or placement.end > origin - 0x70000 or
                    not re.search(r"\.bss\s*:\s*\{[^}]*\}\s*>\s*data", script) or
                    not path.with_suffix("").with_suffix(".o").is_file()):
                return None
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        objects = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in project.glob("*.o")}
    except (OSError, ValueError, KeyError):
        return None
    # Parallel linker diagnostics do not identify a core. The smallest
    # reported overflow is a proven lower bound for at least one core, and
    # every final script above ends its data region at the actual 64-KiB limit.
    stack_evidence = ({"stack_observation_artifacts_sha256": measured.artifacts_sha256,
                       "stack_objdump_version": measured.objdump_version}
                      if isinstance(measured, ProbeStacks) else
                      {"probe_link_inputs_sha256": measured.link_inputs_sha256, "readelf_version": measured.readelf_version})
    return ResourceConflict("core_data", 65536 + min(size for _, size in overflows), 65536,
                            {"measured_stack": measured.required_stack, **stack_evidence, "linker_scripts_sha256": hashes,
                             "link_objects_sha256": objects, "required_is_lower_bound": True, "linker_error": str(error)})


@dataclass(frozen=True)
class ProbeCoreStack:
    column: int
    row: int
    worst_case: int
    analysis_only: bool


@dataclass(frozen=True)
class ProbeStacks:
    cores: tuple[ProbeCoreStack, ...]
    artifacts_sha256: str
    objdump_version: str

    @property
    def required_stack(self):
        return max(core.worst_case for core in self.cores)


def placement_conflict(placement, evidence):
    from broadcast_split_dataflow import DMA_ZERO_BYTES
    overflow=placement.overflow
    kind='core_data' if placement.memory is MemoryKind.CORE else 'memory_tile_data'
    capacity=65536 if kind=='core_data' else 524288
    reserved=capacity-overflow.capacity_bytes
    if reserved not in ((0,) if kind=='core_data' else (0,DMA_ZERO_BYTES)):
        raise ValueError('unverified program placement reserve')
    return ResourceConflict(kind,overflow.required_bytes+reserved,capacity,
                            dict(evidence,storage_lower_bound=asdict(overflow),reserved_bytes=reserved))


def retained_probe_static_conflict(engines, measured: ProbeStacks):
    from stage_storage import align_up

    retained = [core for core in measured.cores if not core.analysis_only]
    if not retained:
        return None
    witness = max(retained, key=lambda core: core.worst_case)
    budget = align_up(witness.worst_case, 64)
    if budget <= 64:
        return None  # The original probe placement already fit this budget.
    placement = place_program(engines, stack_bytes=budget)
    if not isinstance(placement, ProgramMemoryConflict):
        return None  # Only the analysis cores made the rebudgeted placement overflow.
    return placement_conflict(placement,
        {'measured_stack': witness.worst_case, 'stack_budget': budget,
         'retained_probe_core': [witness.column, witness.row],
         'stack_observation_artifacts_sha256': measured.artifacts_sha256,
         'stack_objdump_version': measured.objdump_version, 'required_is_lower_bound': True})


def _expanded_probe_script(script):
    from program_resources import data_placement

    region = re.compile(r"\bdata\s*\(!RX\)\s*:\s*ORIGIN\s*=\s*(0x[0-9a-fA-F]+),\s*LENGTH\s*=\s*(0x[0-9a-fA-F]+)")
    matches = list(region.finditer(script))
    if len(matches) != 1 or re.search(r'(?<![\w.])(?:LENGTH|LEN|l|ORIGIN|ORG|o)\s*\(', script):
        return None
    match = matches[0]
    origin, length = (int(value, 16) for value in match.groups())
    placement = data_placement(script, ())
    if (not 0x70000 <= origin < 0x80000 or origin + length != 0x80000 or
            placement.regions['stack'] != [0, 64] or placement.end != origin - 0x70000 or
            not all(re.search(rf'\{section}\s*:\s*\{{[^}}]*\}}\s*>\s*data', script) for section in ('.data', '.bss'))):
        return None
    # The extra region is for disassembly only. Neither it nor an ELF using
    # it is installed. Keep the origin and all symbols/absolute addresses.
    return script[:match.start(2)] + hex(length + 0x10000) + script[match.end(2):]


def recover_probe_stacks(project, error, peano):
    """Recover stack observations only; never certify memory from this link."""
    from pathlib import Path
    import subprocess
    import tempfile
    from program_resources import ResourceOverflow, observe_stack

    overflows = _link_data_overflows(error)
    if not overflows:
        return None
    project = Path(project).resolve()
    tools = Path(peano).resolve() / 'bin'
    expected = {(c, r): f'main_core_{c}_{r}' for c in range(8) for r in range(2, 6)}
    present = {p.stem for p in project.glob('main_core_*_*.elf')}
    missing = set(expected.values()) - present
    # One or more overflows must be attributed to actual missing cores. If
    # aiecc canceled a core without complete inputs, fail closed.
    if not 1 <= len(missing) <= min(4, len(overflows)) or present - set(expected.values()):
        return None
    try:
        with tempfile.TemporaryDirectory(prefix='stack-analysis-', dir=project) as scratch:
            scratch = Path(scratch)
            cores, reproduced = [], []
            digest = hashlib.sha256()
            for source in sorted([project / 'aie.mlir', *project.glob('*.cc'), *project.glob('*.o'),
                                  *project.glob('main_core_*_*.ld.script')]):
                digest.update(source.name.encode() + b'\0' + source.read_bytes())
            for (c, r), core in expected.items():
                elf = project / f'{core}.elf'
                if core in missing:
                    script = project / f'{core}.ld.script'
                    expanded = _expanded_probe_script(script.read_text())
                    if expanded is None or not (project / f'{core}.o').is_file():
                        return None
                    def relink(script, target):
                        return subprocess.run([str(tools / 'clang'), '--target=aie2p-none-unknown-elf',
                                               str(project / f'{core}.o'), '-Wl,--gc-sections',
                                               '-Xlinker', '-T', '-Xlinker', str(script), '-o', str(target)], cwd=project,
                                              capture_output=True, text=True, timeout=15)
                    elf = scratch / elf.name
                    result = relink(script, elf)
                    again = _link_data_overflows(result.stderr)
                    if result.returncode != 1 or elf.exists() or not again or result.stdout.strip():
                        return None
                    reproduced.extend(again)
                    synthetic = scratch / script.name
                    synthetic.write_text(expanded)
                    digest.update(b'analysis-script\0' + synthetic.name.encode() + b'\0' + synthetic.read_bytes())
                    result = relink(synthetic, elf)
                    if result.returncode or result.stderr.strip() or result.stdout.strip():
                        return None
                kind = b'analysis-elf' if core in missing else b'retained-elf'
                digest.update(kind + b'\0' + elf.name.encode() + b'\0' + elf.read_bytes())
                listing = subprocess.run([str(tools / 'llvm-objdump'), '-d', '--no-show-raw-insn', str(elf)],
                                         check=True, capture_output=True, text=True, timeout=15).stdout
                cores.append(ProbeCoreStack(c, r, observe_stack(listing, 64).worst_case, core in missing))
            if sorted(overflows) != sorted(reproduced):
                return None
            version = subprocess.run([str(tools / 'llvm-objdump'), '--version'], check=True,
                                     capture_output=True, text=True, timeout=10).stdout.strip()
            result = ProbeStacks(tuple(cores), digest.hexdigest(), version)
            return result if result.required_stack > 64 else None
    except (OSError, ValueError, KeyError, ResourceOverflow, subprocess.SubprocessError):
        return None


def can_inspect_failed_build_code(project, error):
    # A failed link can leave valid ELFs for some cores. Those cannot justify
    # a stack retry or a code-capacity conflict for the failed image.
    if "ld.lld" in str(error) or "Error linking ELF file" in str(error):
        return False
    expected = {f"main_core_{c}_{r}.elf" for c in range(8) for r in range(2, 6)}
    return {p.name for p in project.glob("main_core_*_*.elf") if p.is_file()} == expected


def build_program_stream(out, engines, argument_types, emit_sequence, key, *, keep_prj=False, contract=None):
    return _build_program(out, engines, ProgramStream(key, argument_types, emit_sequence),
                          keep_prj=keep_prj, contract=contract)


def build_program_image(out, engines, *, keep_prj=False, contract=None):
    return _build_program(out, engines, None, keep_prj=keep_prj, contract=contract)


def _overflow_proposal_identity(engines, placement):
    # There is no realizable layout to hash. Bind the failure to the exact
    # placement inputs and resource proof in the existing 16-hex field.
    facts = (PROFILE, 64, [(e.name, e.variant, e.parameter_words, e.persistent_bytes, e.input_depth,
                            asdict(e.core), asdict(e.memory)) for e in engines],
             placement.memory.value, asdict(placement.overflow))
    payload = json.dumps(facts, sort_keys=True, separators=(',', ':'), default=lambda value: value.value)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _build_program(out, engines, stream, *, keep_prj=False, contract=None):
    """Link, observe, rebudget and verify an image before publishing any stream.

    The initial small stack is a non-executable placement probe. Re-link with
    the measured stack until it fits. Never infer a split from old reservations
    or publish the probe image. Streams use the final placement identity.
    """
    import fcntl
    from pathlib import Path
    import shutil
    import tempfile
    import aie.utils.config as config
    from aie.dialects.aie import AIEDevice, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from aie.utils.compile.utils import compile_external_kernel, compile_mlir_module
    from dma_program import ProgramDma
    from xdna_tools.kernel_object_cache import managed_kernel_cache
    from program_resources import ResourceOverflow, collect_resource_facts, verify_resource_facts
    from stage_storage import align_up

    engines = tuple(engines)
    if stream is None:
        import numpy as np
        from aie.ir import ShapedType

        # Image compilation needs the five-pointer ABI, not future tensor
        # extents or a fabricated transfer. The empty sequence is never published.
        opaque = np.ndarray[(ShapedType.get_dynamic_size(),), np.dtype[np.uint8]]
        argument_types = (opaque,) * STREAM_ABI["arguments"]
        key = "image"
    else:
        argument_types, key = stream.argument_types, stream.key
        if len(argument_types) != STREAM_ABI["arguments"]:
            raise ValueError("the shared program ABI requires five tensor arguments")
        if not key or Path(key).name != key or key in (".", ".."):
            raise ValueError("stream key must be one filename component")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image, report_path = out / "program.xclbin", out / "program.resources.json"
    source = program_source_identity()
    conflict_path = out / "program.conflict.json"
    request = [(e.name, e.variant) for e in engines]
    # JSON round-tripping normalizes tuples before comparing persisted data.
    request = json.loads(json.dumps(request))
    proposal = place_program(engines, stack_bytes=64)
    proposal_identity = (proposal.identity if isinstance(proposal, ProgramPlacement)
                         else _overflow_proposal_identity(engines, proposal))
    # Same-key lowerings may overlap after the image lock is released. Each
    # job owns its stream and compiler workspace until the final atomic rename.
    # Keep failed jobs for diagnostics, never reuse their possibly stale ELFs.
    job = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=out))
    temporary_stream = job / "stream.bin"
    flags = ["--alloc-scheme=basic-sequential"]

    external_kernels = ()
    object_cache = managed_kernel_cache(Path(__file__).parent, config.peano_install_dir())

    def generate(placement, work=None):
        nonlocal external_kernels
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                program = emit_program(placement)
                if work is not None:
                    external_kernels = program.kernels
                    staged = set()
                    for kernel in external_kernels:
                        if kernel.object_file_name in staged:
                            continue  # Several IR entry points can share one object.
                        if object_cache is None:
                            compile_external_kernel(kernel, str(work), "aie2p")
                        else:
                            object_cache.stage(kernel, work, "aie2p", compile_external_kernel)
                        staged.add(kernel.object_file_name)

                @runtime_sequence(*argument_types)
                def sequence(*arguments):
                    if stream is not None:
                        stream.emit(program, ProgramDma(), *arguments)
            ctx.module.operation.verify()
            return str(ctx.module)

    built_stream = False
    with (out / ".program.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if conflict_path.exists():
            failure = json.loads(conflict_path.read_text())
            if (not isinstance(failure, dict) or set(failure) != {"schema", "source_identity", "request", "proposal_identity", "stream_contract", "conflict", "message"} or
                    type(failure["schema"]) is not int or failure["schema"] != 1 or
                    failure["source_identity"] != source or failure["request"] != request or
                    proposal_identity is None or failure["proposal_identity"] != proposal_identity or
                    failure["stream_contract"] != contract or not isinstance(failure["message"], str)):
                raise ValueError("cached conflict differs from the program request or sources")
            conflict = ResourceConflict.from_dict(failure["conflict"])
            if image.exists():
                raise ValueError("a program cannot have both a verified image and a resource conflict")
            raise ResourceOverflow(conflict, failure["message"])
        if not image.exists():
            try:
                budget = 64
                measured = None
                original_probe_error = None
                while True:
                    placement = proposal if budget == 64 else place_program(engines, stack_bytes=budget)
                    if isinstance(placement, ProgramMemoryConflict):
                        if isinstance(measured, ProbeStacks):
                            conflict = retained_probe_static_conflict(engines, measured)
                            if conflict is None:
                                raise original_probe_error
                            raise ResourceOverflow(conflict, f"retained probe stack proves storage exceeds capacity: "
                                                   f"{conflict.required} > {conflict.capacity} B")
                        if measured is None:
                            for engine in engines:
                                single = place_program((engine,), stack_bytes=budget)
                                if isinstance(single, ProgramMemoryConflict):
                                    raise ValueError(f"standalone engine {engine.name} storage exceeds capacity: "
                                                     f"{single.overflow.required_bytes} > {single.overflow.capacity_bytes} B "
                                                     f"({single.memory.value})")
                            conflict = placement_conflict(placement,
                                {"static_placement": proposal_identity, "stack_budget": budget})
                            raise ResourceOverflow(conflict, f"combined program storage exceeds capacity: "
                                                   f"{conflict.required} > {conflict.capacity} B")
                        conflict = placement_conflict(placement,
                            {"measured_stack": measured.required_stack, "stack_budget": budget,
                             "link_inputs_sha256": measured.link_inputs_sha256})
                        raise ResourceOverflow(conflict, f"measured program storage exceeds capacity: {conflict.required} > {conflict.capacity} B")
                    work = job / f".{key}.stack{budget}.prj"
                    work.mkdir(exist_ok=True)
                    candidate = work / "candidate.xclbin"
                    module = generate(placement, work)
                    (work / "generated.mlir").write_text(module)
                    compile_error = None
                    try:
                        compile_mlir_module(module, insts_path=str(temporary_stream), xclbin_path=str(candidate),
                                            work_dir=str(work), options=flags)
                    except Exception as error:
                        # The pinned CDO step rejects code overflow after linking.
                        # Use those ELFs only to report a verified resource failure,
                        # never to hide an unrelated compiler error.
                        compile_error = error
                        conflict = verified_link_data_overflow(work, error, measured, budget)
                        if conflict is not None:
                            raise ResourceOverflow(conflict, f"linked data needs at least {conflict.required} > {conflict.capacity} B") from error
                        if budget == 64 and measured is None:
                            recovered = recover_probe_stacks(work, error, config.peano_install_dir())
                            if recovered is not None:
                                original_probe_error = error
                                measured, budget = recovered, align_up(recovered.required_stack, 64)
                                continue
                        if not can_inspect_failed_build_code(work, error):
                            raise
                    try:
                        facts = collect_resource_facts(work, Path(config.peano_install_dir()) / "bin/llvm-readelf")
                    except Exception as proof_error:
                        if compile_error is not None:
                            raise compile_error from proof_error
                        raise
                    code_overflow = max(c.code_end for c in facts.cores) > 16384
                    if compile_error is not None and not code_overflow:
                        raise compile_error
                    needed = align_up(facts.required_stack, 64)
                    if needed > budget:
                        # Code can change with placement. A small-stack probe is
                        # not the final code-conflict proof, even if CDO rejected it.
                        measured, budget = facts, needed
                        continue
                    report = verify_resource_facts(facts)
                    if compile_error is not None:
                        raise compile_error
                    report.update(program="shared_program", source_identity=source, request=request,
                                  static_identity=placement.identity, stack_budget=budget)
                    if contract is not None:
                        report["stream_contract"] = contract
                    temporary_report = out / ".program.resources.json.tmp"
                    temporary_report.write_text(json.dumps(report, indent=2) + "\n")
                    temporary_report.replace(report_path)
                    candidate.replace(image)
                    built_stream = True
                    break
            except ResourceOverflow as error:
                conflict = error.conflict
                if isinstance(placement, ProgramPlacement):
                    conflict = replace(conflict, evidence={**conflict.evidence, "static_identity": placement.identity,
                                                          "stack_budget": budget})
                if len(engines) == 1 and conflict.resource == 'code' and external_kernels:
                    from kernel_declarations import code_size_evidence
                    evidence = code_size_evidence(work, external_kernels, config.peano_install_dir())
                    conflict = replace(conflict, evidence={**conflict.evidence, 'single_engine_code': evidence})
                failure = {"schema": 1, "source_identity": source, "request": request, "proposal_identity": proposal_identity,
                           "stream_contract": contract,
                           "conflict": conflict.to_dict(), "message": str(error)}
                temporary = job / "conflict.json"
                temporary.write_text(json.dumps(failure, indent=2) + "\n")
                temporary.replace(conflict_path)
                raise
        report = json.loads(report_path.read_text())
        if report["source_identity"] != source or report["request"] != request:
            raise ValueError("program sources or engine request differ from the cached image")
        if report.get("stream_contract") != contract:
            raise ValueError("stream contract differs from the cached program")
        placement = place_program(engines, stack_bytes=report["stack_budget"])
        if not isinstance(placement, ProgramPlacement) or placement.identity != report["static_identity"]:
            raise ValueError("stream placement differs from the cached program ABI")
    if stream is not None:
        if not built_stream:
            work = job / f".{key}.prj"
            work.mkdir(exist_ok=True)
            compile_mlir_module(generate(placement), insts_path=str(temporary_stream), work_dir=str(work),
                                options=["--no-compile", "--no-link", *flags])
        temporary_stream.replace(out / f"{key}.bin")
    if not keep_prj:
        shutil.rmtree(job)
    return placement
