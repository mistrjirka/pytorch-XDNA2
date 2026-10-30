"""Kernel declarations for the existing window data path.

Keep declarations separate from FIFO allocation and stage instruction emission.
Compatibility programs still call stub entry points. Explicit engine selections
emit only the selected kernels and their shared dependencies.
"""
from dataclasses import dataclass
from aie.iron import ExternalFunction


@dataclass(frozen=True)
class KernelSpec:
    symbol: str
    arguments: tuple[str, ...]
    flags: tuple[str, ...]
    body: str | None = None
    enabled_flags: tuple[tuple[str, str], ...] = ()


def declare_window_kernels(source, types, defines, kept, selection=None):
    kernels = {}
    if selection is not None:
        kept = selection.bodies
    for spec in window_kernel_specs():
        if selection is not None and spec.symbol not in selection.kernels:
            continue
        flags = [flag.format_map(defines) for flag in spec.flags]
        if selection is not None and spec.symbol == "matmul_window" and "conv" not in selection.engines:
            flags.append("-DMAX_ONLY")
        if spec.body is not None and spec.body not in kept:
            flags.append("-DSTUB_BODY")
        flags.extend(flag for fragment, flag in spec.enabled_flags if fragment in kept)
        kernels[spec.symbol] = ExternalFunction(
            spec.symbol, source_file=str(source), arg_types=[types[name] for name in spec.arguments],
            compile_flags=flags, use_chess=False)
    return kernels


def window_kernel_specs():
    common = ("-DDIM_M={DIM_M}", "-DDIM_K={DIM_K}", "-DDIM_N={DIM_N}", "-I{include}")
    pro = common + ("-DPROLOGUE_ONLY", "-DWIN_R={WIN_R}", "-DGROUP_OUT={GROUP_OUT}",
                    "-DRTP_CORE={RTP_CORE}", "-DRTP_PSTEP={RTP_PSTEP}", "-DRTP_PWIN={RTP_PWIN}",
                    "-DRTP_SEG={RTP_SEG}")
    epi = common + ("-DEPILOGUE_ONLY", "-DWIN_R={WIN_R}", "-DGROUP_OUT={GROUP_OUT}",
                    "-DRTP_CORE={RTP_CORE}", "-DRTP_EPID={RTP_EPID}", "-DRTP_NPASS={RTP_NPASS}")
    stats = common + ("-DSTATS_ONLY", "-DGROUP_OUT={GROUP_OUT}", "-DRTP_CORE={RTP_CORE}",
                      "-DRTP_NPASS={RTP_NPASS}")
    # This order preserves the current builder's external-function declaration
    # order. Max shares the tap walker, and stats shares the epilogue emitter.
    return (
        KernelSpec("zero_kernel_bf16", ("c",), common + ("-DZERO_ONLY",)),
        KernelSpec("matmul_window", ("a", "b", "c", "i32", "i32"),
                   common + ("-DWINDOW_ONLY", "-DWIN_R={WIN_R}"), enabled_flags=(("max", "-DMAX_BODY"),)),
        KernelSpec("prologue_begin", ("state",), pro + ("-DPROLOGUE_BEGIN",)),
        KernelSpec("epilogue_half", ("a", "b", "c", "i32", "i32", "i32", "rtp", "est"), epi, "epilogue"),
        KernelSpec("epilogue_begin", ("est",), epi + ("-DEPI_BEGIN",)),
        KernelSpec("epilogue_emit", ("c", "est"), epi + ("-DEPI_EMIT",)),
        KernelSpec("materialize_half", ("a", "c", "i32", "i32", "i32", "i32"),
                   common + ("-DMATERIALIZE_ONLY", "-DWIN_R={WIN_R}")),
        KernelSpec("stats_group", ("c", "rtp", "est", "geo"), stats, "stats"),
        KernelSpec("stats_begin", ("b", "geo"), stats + ("-DSTATS_BEGIN",), "stats"),
        KernelSpec("coef_chunk", ("a", "b", "c", "rtp"),
                   common + ("-DCOEF_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}", "-Os"), "coef"),
        KernelSpec("prologue_window", ("a", "b", "rtp", "state"), pro,
                   enabled_flags=(("max", "-DPRO_PAD"),)),
        KernelSpec("phase_unit", ("a", "b", "c", "rtp", "state", "i32"),
                   common + ("-DPHASE_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}", "-DRTP_PU={RTP_PU}",
                             "-DRTP_PNW={RTP_PNW}", "-DRTP_PIT={RTP_PIT}", "-DRTP_QCH={RTP_QCH}"), "phase"),
        KernelSpec("pool_unit", ("a", "b", "c", "rtp", "state", "i32"),
                   common + ("-DPOOL_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}", "-DRTP_PNW={RTP_PNW}",
                             "-DRTP_PIT={RTP_PIT}", "-DRTP_QCH={RTP_QCH}"), "pool"),
    )
