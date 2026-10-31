"""Read linked code, stack and data placement before publishing a program.

ELF data sections do not describe buffer storage or stack reservations: those
come from the core linker scripts. The worst-case stack comes from the linked
code's call graph (frame sizes from the `paddxm [sp]` prologues), because the
linked ELF keeps a `.stack_sizes` entry only for `_main_init`. The report is
the resource planner's input; data-path (DMA, route) compatibility is
checked by the program builders, not here.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess


from program_catalogue import ResourceConflict


class ResourceOverflow(ValueError):
    def __init__(self, conflict, message):
        super().__init__(message)
        self.conflict = conflict


@dataclass(frozen=True)
class AllocatedSection:
    name: str
    address: int
    size: int
    executable: bool


@dataclass(frozen=True)
class CoreResources:
    column: int
    row: int
    code_bytes: int
    code_end: int
    elf_sha256: str
    sections: tuple[AllocatedSection, ...]
    symbols: tuple[str, ...]
    stack: "StackUse"
    data: "DataPlacement"


@dataclass(frozen=True)
class StackUse:
    reserved: int
    worst_case: int
    deepest_path: tuple[str, ...]
    frames: dict


@dataclass(frozen=True)
class DataPlacement:
    """Own-tile data memory (local addresses 0..64 KB): named regions and the
    highest byte any of them reaches."""
    regions: dict
    end: int


_OWN_DATA = 0x70000
_DATA_BYTES = 0x10000
_FUNCTION = re.compile(r"^([0-9a-f]+) <([^>]+)>:$")
_INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+(.*)$")
_FRAME = re.compile(r"paddxm\s+\[sp\],\s*#(-?0x[0-9a-f]+|-?\d+)")
_CALL = re.compile(r"\bjl\s+(#0x[0-9a-f]+|\S+)")
_JUMP = re.compile(r"\bj\s+#(0x[0-9a-f]+)")


def observe_stack(disassembly, reserved):
    """Worst-case stack depth over the call graph from `__start`.

    Raises on what static analysis cannot bound: an indirect call, recursion,
    or a stack-pointer change other than an immediate `paddxm`. Local labels
    (`.LBB...`) belong to the function before them.
    """
    starts, frames, calls = [], {}, {}
    current = None
    for line in disassembly.splitlines():
        if m := _FUNCTION.match(line):
            if not m[2].startswith("."):
                current = m[2]
                starts.append((int(m[1], 16), current))
                frames.setdefault(current, 0)
                calls.setdefault(current, set())
            continue
        m = _INSTRUCTION.match(line)
        if m is None or current is None:
            continue
        text = m[2]
        for frame in _FRAME.finditer(text):
            size = int(frame[1], 0)
            frames[current] = max(frames[current], size)
        # Only writes to sp matter (reading it for a local's address does not).
        for write in re.finditer(r"\b(\w+)\s+\[?sp\]?\s*,", text):
            if not (write[1] == "paddxm" and _FRAME.search(text)) and not (current == "__start" and write[1] == "movxm"):
                raise ValueError(f"{current}: unbounded stack-pointer change: {text.strip()}")
        for call in _CALL.finditer(text):
            if not call[1].startswith("#"):
                raise ValueError(f"{current}: indirect call {text.strip()}")
            calls[current].add(int(call[1][1:], 16))
        for jump in _JUMP.finditer(text):
            calls[current].add(("tail", int(jump[1], 16)))
    starts.sort()
    if not starts:
        raise ValueError("no functions in the disassembly")

    def owner(address):
        name = None
        for start, function in starts:
            if start > address:
                break
            name = function
        return name

    edges = {}
    for function, targets in calls.items():
        resolved = set()
        for target in targets:
            tail = isinstance(target, tuple)
            address = target[1] if tail else target
            callee = owner(address)
            if callee is None:
                raise ValueError(f"{function}: call outside the code")
            if tail and callee == function:
                continue  # a branch inside the function
            if any(start == address for start, _ in starts) or not tail:
                resolved.add(callee)
        edges[function] = resolved

    def deepest(function, path):
        if function in path:
            raise ValueError("recursive calls: " + " -> ".join((*path, function)))
        best = (0, ())
        for callee in edges.get(function, ()):
            best = max(best, deepest(callee, (*path, function)))
        return frames[function] + best[0], (function, *best[1])

    entry = "__start" if "__start" in frames else starts[0][1]
    worst, chain = deepest(entry, ())
    return StackUse(reserved, worst, chain, {f: s for f, s in frames.items() if s})


def stack_use(disassembly, reserved):
    use = observe_stack(disassembly, reserved)
    if use.worst_case > reserved:
        raise ValueError(f"worst-case stack {use.worst_case} B exceeds the {reserved} B reservation: "
                         + " -> ".join(use.deepest_path))
    return use


def data_placement(script, data_sections):
    """Own-tile regions from a core linker script, plus the linked data
    sections. Raises on overlap or overflow of the 64 KB data memory."""
    regions, cursor, pending = {}, None, None
    # The placement statements follow the SECTIONS block: one per line.
    statements = (s.strip().splitlines()[-1].strip() for s in re.sub(r"/\*.*?\*/", "", script).split(";") if s.strip())
    for statement in statements:
        if m := re.fullmatch(r"\.\s*=\s*(0x[0-9A-Fa-f]+|\d+)", statement):
            cursor, pending = int(m[1], 0), None
        elif m := re.fullmatch(r"([A-Za-z_][\w]*)\s*=\s*\.", statement):
            pending = m[1]
        elif m := re.fullmatch(r"\.\s*\+=\s*(0x[0-9A-Fa-f]+|\d+)", statement):
            size = int(m[1], 0)
            if cursor is not None and _OWN_DATA <= cursor < _OWN_DATA + _DATA_BYTES:
                name = "stack" if pending == "_sp_start_value_DM_stack" else pending or f"anonymous_{cursor:x}"
                regions[name] = (cursor - _OWN_DATA, size)
            if cursor is not None:
                cursor += size
            pending = None
    for section in data_sections:
        if _OWN_DATA <= section.address < _OWN_DATA + _DATA_BYTES:
            regions[section.name] = (section.address - _OWN_DATA, section.size)
    ordered = sorted(regions.items(), key=lambda item: item[1][0])
    for (left, (la, ls)), (right, (ra, _)) in zip(ordered, ordered[1:]):
        if la + ls > ra:
            raise ValueError(f"data regions overlap: {left} and {right}")
    end = max((a + s for a, s in regions.values()), default=0)
    if "stack" not in regions:
        raise ValueError("linker script has no stack reservation")
    if end > _DATA_BYTES:
        conflict = ResourceConflict("core_data", end, _DATA_BYTES, {"regions": regions})
        raise ResourceOverflow(conflict, f"data placement ends at {end} B, past the {_DATA_BYTES} B data memory")
    return DataPlacement({name: list(region) for name, region in ordered}, end)


def parse_allocated_sections(report):
    """Boundary parser for the pinned llvm-readelf JSON output."""
    try:
        summary = report["FileSummary"]
        if summary["Format"] != "elf32-aie" or summary["Arch"] != "aie2p":
            raise ValueError("expected an AIE2P ELF")
        allocated = []
        for entry in report["Sections"]:
            section = entry["Section"]
            name, address, size, flags = (section["Name"]["Name"], section["Address"],
                                          section["Size"], section["Flags"]["Value"])
            if not isinstance(name, str) or any(type(n) is not int or n < 0 for n in (address, size, flags)):
                raise ValueError("invalid ELF section metadata")
            if address + size > 1 << 32:
                raise ValueError("ELF section exceeds its 32-bit address space")
            if flags & 2 and size:  # SHF_ALLOC; debug/string/symbol tables do not occupy NPU memory
                allocated.append(AllocatedSection(name, address, size, bool(flags & 4)))
        executable = sorted((s for s in allocated if s.executable), key=lambda s: s.address)
        if not executable:
            raise ValueError("ELF has no allocated code")
        for left, right in zip(executable, executable[1:]):
            if left.address + left.size > right.address:
                raise ValueError("overlapping executable sections")
        return tuple(allocated)
    except (KeyError, TypeError) as error:
        raise ValueError("unrecognised llvm-readelf section report") from error


def collect_resource_facts(project, readelf, objdump=None):
    project = Path(project)
    elfs = sorted(project.glob("main_core_*_*.elf"))
    if not elfs:
        raise ValueError(f"no linked core ELFs in {project}")
    result = subprocess.run([str(readelf), "--elf-output-style=JSON", "--sections", "--symbols", *map(str, elfs)],
                            check=True, capture_output=True, text=True, timeout=60)
    reports = json.loads(result.stdout)
    if not isinstance(reports, list) or len(reports) != len(elfs):
        raise ValueError("llvm-readelf did not report every core")
    expected = {str(p): p for p in elfs}
    cores = []
    for report in reports:
        sections = parse_allocated_sections(report)
        try:
            elf = expected.pop(report["FileSummary"]["File"])
        except (KeyError, TypeError) as error:
            raise ValueError("unexpected or duplicate core ELF report") from error
        tile = re.fullmatch(r"main_core_(\d+)_(\d+)\.elf", elf.name)
        if tile is None:
            raise ValueError(f"unrecognised core ELF name: {elf.name}")
        try:
            symbols = tuple(entry["Symbol"]["Name"]["Name"] for entry in report["Symbols"])
        except (KeyError, TypeError) as error:
            raise ValueError("unrecognised llvm-readelf symbol report") from error
        if not all(isinstance(name, str) for name in symbols):
            raise ValueError("invalid ELF symbol name")
        code = [s for s in sections if s.executable]
        script = elf.with_suffix(".ld.script").read_text()
        data = data_placement(script, [s for s in sections if not s.executable])
        objdump = objdump or Path(readelf).with_name("llvm-objdump")
        listing = subprocess.run([str(objdump), "-d", "--no-show-raw-insn", str(elf)], check=True,
                                 capture_output=True, text=True, timeout=60).stdout
        stack = observe_stack(listing, data.regions["stack"][1])
        cores.append(CoreResources(int(tile[1]), int(tile[2]), sum(s.size for s in code),
                                   max(s.address + s.size for s in code), hashlib.sha256(elf.read_bytes()).hexdigest(),
                                   sections, symbols, stack, data))
    inputs = hashlib.sha256()
    for source in sorted([project / "aie.mlir", *project.glob("*.cc"), *project.glob("*.o")]):
        inputs.update(source.name.encode() + b"\0" + source.read_bytes())
    version = subprocess.run([str(readelf), "--version"], check=True, capture_output=True, text=True, timeout=10)
    return ResourceFacts(tuple(cores), inputs.hexdigest(), version.stdout.strip())


@dataclass(frozen=True)
class ResourceFacts:
    cores: tuple[CoreResources, ...]
    link_inputs_sha256: str
    readelf_version: str

    @property
    def required_stack(self):
        return max(core.stack.worst_case for core in self.cores)


def verify_resource_facts(facts, code_limit=16384):
    # Observations can propose a new stack budget, but are never a verified
    # report until the actual linked image fits all three memory limits.
    cores = facts.cores
    # Gaps and section placement matter too: summing .text alone can undercount
    # code memory when the linker introduces another executable section.
    overflow = [f"({c.column},{c.row}): {c.code_end}" for c in cores if c.code_end > code_limit]
    if overflow:
        conflict = ResourceConflict("code", max(c.code_end for c in cores), code_limit,
                                    {"link_inputs_sha256": facts.link_inputs_sha256,
                                     "readelf_version": facts.readelf_version,
                                     "cores": [{"column": c.column, "row": c.row, "code_end": c.code_end} for c in cores]})
        raise ResourceOverflow(conflict, f"linked code exceeds {code_limit} bytes: " + ", ".join(overflow))
    for core in cores:
        use = core.stack
        if use.worst_case > use.reserved:
            raise ValueError(f"worst-case stack {use.worst_case} B exceeds the {use.reserved} B reservation: "
                             + " -> ".join(use.deepest_path))
    return {"schema": 2, "target": "npu2", "code_limit": code_limit, "code_verified": True,
            "stack_verified": True, "data_placement_verified": True, "data_path_verified": False,
            "link_inputs_sha256": facts.link_inputs_sha256, "readelf_version": facts.readelf_version,
            "cores": [asdict(core) for core in cores]}


def collect_code_resources(project, readelf, code_limit=16384, objdump=None):
    return verify_resource_facts(collect_resource_facts(project, readelf, objdump), code_limit)


def write_code_resources(project, destination, program, selection=None):
    import aie.utils.config as config
    report = collect_code_resources(project, Path(config.peano_install_dir()) / "bin" / "llvm-readelf")
    report["program"] = program
    report["selection"] = None if selection is None else asdict(selection)
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(destination)
