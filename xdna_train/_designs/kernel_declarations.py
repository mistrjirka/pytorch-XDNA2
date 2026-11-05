"""Shared external-kernel declarations for engine modules."""
from dataclasses import dataclass


@dataclass(frozen=True)
class KernelSpec:
    symbol: str
    arguments: tuple[str, ...]
    flags: tuple[str, ...]
    body: str | tuple[str, ...] | None = None  # the fragments (any of them) that keep it
    enabled_flags: tuple[tuple[str, str], ...] = ()


def unique_kernel_specs(specs):
    declared = {}
    for spec in specs:
        if spec.symbol in declared and declared[spec.symbol] != spec:
            raise ValueError(f"conflicting kernel declaration: {spec.symbol}")
        declared.setdefault(spec.symbol, spec)
    return tuple(declared.values())


def declare_kernels(source, types, defines, specs, *, kept=(), extra_flags=None):
    from aie.iron import ExternalFunction

    kernels = {}
    for spec in unique_kernel_specs(specs):
        flags = [flag.format_map(defines) for flag in spec.flags]
        flags.extend((extra_flags or {}).get(spec.symbol, ()))
        bodies = (spec.body,) if isinstance(spec.body, str) else spec.body
        if bodies is not None and not set(bodies) & set(kept):
            flags.append("-DSTUB_BODY")
        flags.extend(flag for fragment, flag in spec.enabled_flags if fragment in kept)
        kernels[spec.symbol] = ExternalFunction(
            spec.symbol, source_file=str(source), arg_types=[types[name] for name in spec.arguments],
            compile_flags=flags, use_chess=False)
    return kernels
