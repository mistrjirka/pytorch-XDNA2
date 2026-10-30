"""Read linked code usage before publishing a program binary.

ELF data sections do not describe FIFO storage or stack reservations. This
report verifies code placement only, not full data-path compatibility. Retain
compiler input hashes so a later resource planner can consume verified builds
without treating additive kernel estimates as exact linked sizes.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess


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


def collect_code_resources(project, readelf, code_limit=16384):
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
        cores.append(CoreResources(int(tile[1]), int(tile[2]), sum(s.size for s in code),
                                   max(s.address + s.size for s in code), hashlib.sha256(elf.read_bytes()).hexdigest(),
                                   sections, symbols))
    # Gaps and section placement matter too: summing .text alone can undercount
    # code memory when the linker introduces another executable section.
    overflow = [f"({c.column},{c.row}): {c.code_end}" for c in cores if c.code_end > code_limit]
    if overflow:
        raise ValueError(f"linked code exceeds {code_limit} bytes: " + ", ".join(overflow))
    inputs = hashlib.sha256()
    for source in sorted([project / "aie.mlir", *project.glob("*.cc"), *project.glob("*.o")]):
        inputs.update(source.name.encode() + b"\0" + source.read_bytes())
    version = subprocess.run([str(readelf), "--version"], check=True, capture_output=True, text=True, timeout=10)
    return {"schema": 1, "target": "npu2", "code_limit": code_limit, "code_verified": True,
            "data_path_verified": False, "link_inputs_sha256": inputs.hexdigest(), "readelf_version": version.stdout.strip(),
            "cores": [asdict(core) for core in cores]}


def write_code_resources(project, destination, program, selection=None):
    import aie.utils.config as config
    report = collect_code_resources(project, Path(config.peano_install_dir()) / "bin" / "llvm-readelf")
    report["program"] = program
    report["selection"] = None if selection is None else asdict(selection)
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(destination)
