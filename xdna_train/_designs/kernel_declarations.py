"""Shared external-kernel declarations for engine modules."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re


def _optimization(flag):
    return re.fullmatch(r'-O[0123szg]', flag) is not None


@dataclass(frozen=True)
class KernelSpec:
    symbol: str
    arguments: tuple[str, ...]
    flags: tuple[str, ...]
    body: str | tuple[str, ...] | None = None  # the fragments (any of them) that keep it
    enabled_flags: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if sum(map(_optimization, self.flags)) != 1:
            raise ValueError(f'{self.symbol}: KernelSpec requires exactly one explicit optimization level')


def unique_kernel_specs(specs):
    declared = {}
    for spec in specs:
        if spec.symbol in declared and declared[spec.symbol] != spec:
            raise ValueError(f"conflicting kernel declaration: {spec.symbol}")
        declared.setdefault(spec.symbol, spec)
    return tuple(declared.values())


_shared_kernels = ContextVar('shared_kernels', default=None)


@contextmanager
def shared_kernel_scope():
    """Share opted-in declarations within one image, never across IR contexts."""
    token = _shared_kernels.set({})
    try:
        yield
    finally:
        _shared_kernels.reset(token)


def declare_kernels(source, types, defines, specs, *, kept=(), extra_flags=None, shared=False):
    from aie.iron import ExternalFunction

    source = Path(source).resolve()
    source_digest = sha256(source.read_bytes()).hexdigest()
    kernels = {}
    for spec in unique_kernel_specs(specs):
        flags = [flag.format_map(defines) for flag in spec.flags]
        flags.extend((extra_flags or {}).get(spec.symbol, ()))
        bodies = (spec.body,) if isinstance(spec.body, str) else spec.body
        if bodies is not None and not set(bodies) & set(kept):
            flags.append("-DSTUB_BODY")
        flags.extend(flag for fragment, flag in spec.enabled_flags if fragment in kept)
        if sum(map(_optimization, flags)) != 1:
            raise ValueError(f'{spec.symbol}: effective flags override its explicit optimization level')
        # One translation unit can export several entry points. Give their
        # IR declarations the same object path; IRON compiles that path once
        # and AIE's core link-file pass collects unique paths per core. Flags
        # remain ordered: e.g. DW_ONLY and ZERO_ONLY are distinct builds.
        variant = sha256(repr((str(source), source_digest, tuple(flags))).encode()).hexdigest()[:16]
        args = tuple(types[name] for name in spec.arguments)
        shared_kernels = _shared_kernels.get() if shared else None
        signature = (variant, args)
        if shared_kernels is not None and spec.symbol in shared_kernels:
            existing, kernel = shared_kernels[spec.symbol]
            if existing != signature:
                raise ValueError(f'conflicting shared kernel ABI: {spec.symbol}')
        else:
            kernel = ExternalFunction(spec.symbol, object_file_name=f'{source.stem}-{variant}.o',
                                      source_file=str(source), arg_types=list(args),
                                      compile_flags=flags, use_chess=False)
            if shared_kernels is not None:
                shared_kernels[spec.symbol] = (signature, kernel)
        kernels[spec.symbol] = kernel
    return kernels


def code_size_evidence(work, kernels, peano_directory):
    """Retained linked symbols and one serial object A/B per external variant."""
    from subprocess import check_output, CalledProcessError
    from tempfile import TemporaryDirectory
    from aie.utils.compile.utils import compile_cxx_core_function

    work = Path(work).resolve()
    bin_dir = Path(peano_directory) / 'bin'
    evidence = {'objects': {}, 'largest_core': None}

    def sections(path):
        lines = check_output([str(bin_dir/'llvm-size'), '-A', str(path)], text=True)
        return sum(int(line.split()[1]) for line in lines.splitlines() if line.startswith('.text'))

    def symbols(path):
        lines = check_output([str(bin_dir/'llvm-nm'), '-S', '--radix=d', '--demangle', str(path)], text=True)
        result = {}
        for line in lines.splitlines():
            fields = line.split(maxsplit=3)
            if len(fields) == 4 and fields[2] in ('T', 't', 'W', 'w') and fields[1].isdigit() and int(fields[1]):
                result[fields[3]] = int(fields[1])
        return result

    try:
        largest = max(work.glob('main_core_*.elf'), key=sections, default=None)
        if largest is not None:
            evidence['largest_core'] = {'file': largest.name, 'text_bytes': sections(largest), 'symbols': symbols(largest)}
    except (OSError, CalledProcessError, ValueError) as error:
        evidence['linked_error'] = str(error)

    with TemporaryDirectory(prefix='code-size-', dir=work) as scratch:
        for kernel in kernels:
            name = kernel.object_file_name
            if name in evidence['objects']:
                continue
            entry = evidence['objects'][name] = {}
            try:
                retained = work / name
                entry.update(text_bytes=sections(retained), symbols=symbols(retained))
                source = Path(kernel._source_file).resolve()
                copy = Path(scratch) / source.name
                copy.write_bytes(source.read_bytes())
                flags = [f for f in kernel._compile_flags if not _optimization(f)]
                for level in ('-O2','-Oz'):
                    output = Path(scratch) / 'probe.o'
                    compile_cxx_core_function(str(copy), 'aie2p', str(output),
                        include_dirs=[*kernel._include_dirs, str(source.parent)], compile_args=[*flags, level], cwd=scratch)
                    entry[level] = sections(output)
                    entry[level + '_symbols'] = symbols(output)
            except (OSError, CalledProcessError, ValueError, RuntimeError, TypeError) as error:
                entry['diagnostic_error'] = str(error)
    return evidence
