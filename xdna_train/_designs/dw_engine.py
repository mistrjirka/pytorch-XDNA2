"""Weight-gradient engine declarations and chunk execution."""
from kernel_declarations import KernelSpec, declare_kernels
from core_stages import CoreStage


def declare_dw_kernels(source, types, include, window_rows, debug_flags="", *, mapped=False):
    flags = ("-Oz", "-I{include}", "-DWIN_R={WIN_R}", *debug_flags.split())
    specs = (
        KernelSpec("zero_dw_f32", ("acc",), flags + ("-DZERO_ONLY",)),
        KernelSpec("dw_window", ("x", "dy", "acc", "scratch"), flags + ("-DDW_ONLY",)),
    )
    if mapped:
        specs += (
            KernelSpec("dw_map_window", ("map_x", "map_dy", "acc", "scratch"), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_narrow_map", ("acc",), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_add_map_bias", ("map_dy", "acc"), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_narrow_map_bias", ("acc",), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_zero_conv_bias", ("sum",), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_add_conv_bias", ("dy", "sum"), flags + ("-DDW_ONLY",)),
            KernelSpec("dw_emit_conv_bias", ("sum", "acc"), flags + ("-DDW_ONLY",)),
        )
    return declare_kernels(source, types, {"include": include, "WIN_R": window_rows}, specs)


def dw_stage(in_x, in_d, out_c, kernels, scratch):
    return CoreStage("dw", (in_x, in_d, out_c, kernels["zero_dw_f32"], kernels["dw_window"], scratch),
                     (0,), emit_dw)


def emit_dw(in_x, in_d, out_c, zero, dw, scratch, n_steps, *, bias=None, narrow=None, conv_bias=None):
    from aie.iron.controlflow import range_

    acc = out_c.acquire(1)
    zero(acc)
    if bias is not None:
        add_bias, narrow_bias, count = bias  # map bias starts in zeroed, unused dx storage
    if conv_bias is not None:
        zero_bias, add_conv_bias, emit_bias, sums, conv_count = conv_bias
        for _ in range_(conv_count):
            zero_bias(sums)
    for _ in range_(n_steps):
        xw = in_x.acquire(1)
        dy = in_d.acquire(1)
        if bias is not None:
            for _ in range_(count):
                add_bias(dy, acc)
        if conv_bias is not None:
            for _ in range_(conv_count):
                add_conv_bias(dy, sums)
        dw(xw, dy, acc, scratch)
        in_x.release(1)
        in_d.release(1)
    if narrow is not None:
        narrow(acc)
    if bias is not None:
        for _ in range_(count):
            narrow_bias(acc)
    out_c.release(1)
    if conv_bias is not None:
        for _ in range_(conv_count):
            dst = out_c.acquire(1)
            emit_bias(sums, dst)
            out_c.release(1)
