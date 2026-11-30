"""Kernel declarations for the existing window data path.

Keep declarations separate from FIFO allocation and stage instruction emission.
Compatibility programs still call stub entry points. Explicit engine selections
emit only the selected kernels and their shared dependencies.
"""
from kernel_declarations import KernelSpec, declare_kernels


def declare_window_kernels(source, types, defines, kept, selection=None):
    specs = window_kernel_specs()
    extra_flags = {}
    if selection is None:
        # Compatibility programs keep their exact kernel set.
        specs = tuple(spec for spec in specs if spec.symbol not in ("combine_half", "max_mask", "bn_dx_tile"))
    else:
        if "dense" in selection.engines:
            specs += dense_kernel_specs()
        kept = selection.bodies
        specs = tuple(spec for spec in specs if spec.symbol in selection.kernels)
        if "max" in selection.engines and "conv" not in selection.engines:
            extra_flags["matmul_window"] = ("-DMAX_ONLY",)
        if "combine" in selection.engines:
            # combine_half runs sums and materializations too (zero operations).
            specs = tuple(spec for spec in specs if spec.symbol != "materialize_half")
    return declare_kernels(source, types, defines, specs, kept=kept, extra_flags=extra_flags)


def dense_kernel_specs():
    # Same physical A/B/C window arena; dense reads a compact prefix of A
    # and reuses the whole C slot for 32x128 FP32 until the final narrow.
    common = ("-O2", "-I{include}", "-DDENSE_WINDOW_ONLY")
    return (KernelSpec("dense_window_zero", ("c",), common + ("-DDENSE_ZERO",)),
            KernelSpec("dense_window_mac", ("a", "b", "c", "i32"), common + ("-DDENSE_MAC",)),
            KernelSpec("dense_window_narrow", ("c", "i32"), common + ("-DDENSE_NARROW",)))


def window_kernel_specs():
    geometry = ("-DDIM_M={DIM_M}", "-DDIM_K={DIM_K}", "-DDIM_N={DIM_N}", "-I{include}")
    common = ("-O2",) + geometry
    pro = common + ("-DPROLOGUE_ONLY", "-DWIN_R={WIN_R}", "-DGROUP_OUT={GROUP_OUT}",
                    "-DRTP_CORE={RTP_CORE}", "-DRTP_PSTEP={RTP_PSTEP}", "-DRTP_PWIN={RTP_PWIN}",
                    "-DRTP_SEG={RTP_SEG}", "-DRTP_BLOCK_GROUPS={RTP_BLOCK_GROUPS}")
    epi = common + ("-DEPILOGUE_ONLY", "-DWIN_R={WIN_R}", "-DGROUP_OUT={GROUP_OUT}",
                    "-DRTP_CORE={RTP_CORE}", "-DRTP_EPID={RTP_EPID}", "-DRTP_NPASS={RTP_NPASS}")
    stats = common + ("-DSTATS_ONLY", "-DGROUP_OUT={GROUP_OUT}", "-DRTP_CORE={RTP_CORE}",
                      "-DRTP_NPASS={RTP_NPASS}", "-DRTP_MINNER={RTP_MINNER}", "-DRTP_PSTEP={RTP_PSTEP}",
                      "-DRTP_PWIN={RTP_PWIN}", "-DRTP_MSRC={RTP_MSRC}", "-DRTP_MATR={RTP_MATR}")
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
        KernelSpec("bn_dx_tile", ("a", "b", "c", "rtp", "i32", "i32", "est", "i32"),
                   common + ("-DBN_DX_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}",
                             "-DRTP_PSTEP={RTP_PSTEP}", "-DRTP_PWIN={RTP_PWIN}", "-DRTP_MATR={RTP_MATR}"), "bn_dx"),
        KernelSpec("combine_half", ("a", "c", "i32", "i32", "i32", "i32", "i32"),
                   common + ("-DCOMBINE_ONLY", "-DWIN_R={WIN_R}")),
        # reduce (sum statistics) adds the sum stream's tile origins.
        KernelSpec("stats_group", ("c", "rtp", "est", "geo"), stats, ("stats", "reduce"),
                   enabled_flags=(("reduce", "-DSUM_STATS"),)),
        KernelSpec("stats_begin", ("b", "geo"), stats + ("-DSTATS_BEGIN",), ("stats", "reduce")),
        KernelSpec("coef_chunk", ("a", "b", "c", "rtp"),
                   ("-Oz",) + geometry + ("-DCOEF_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}",
                                          "-DRTP_COMB={RTP_COMB}"), "coef"),
        KernelSpec("prologue_window", ("a", "b", "rtp", "state"), pro,
                   enabled_flags=(("max", "-DPRO_PAD"), ("divide", "-DPRO_DIV"))),
        KernelSpec("phase_unit", ("a", "b", "c", "rtp", "state", "i32"),
                   common + ("-DPHASE_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}", "-DRTP_PU={RTP_PU}",
                             "-DRTP_PNW={RTP_PNW}", "-DRTP_PIT={RTP_PIT}", "-DRTP_QCH={RTP_QCH}"), "phase"),
        # Max programs only (state from prologue_window's PRO_PAD build).
        KernelSpec("max_mask", ("c", "rtp", "state"),
                   common + ("-DMAX_MASK", "-DRTP_CORE={RTP_CORE}", "-DRTP_PSTEP={RTP_PSTEP}", "-DRTP_MODE={RTP_MODE}"),
                   "max"),
        KernelSpec("pool_unit", ("a", "b", "c", "rtp", "state", "i32"),
                   common + ("-DPOOL_ONLY", "-DWIN_R={WIN_R}", "-DRTP_CORE={RTP_CORE}", "-DRTP_PNW={RTP_PNW}",
                             "-DRTP_PIT={RTP_PIT}", "-DRTP_QCH={RTP_QCH}"), "pool"),
    )
