"""Kernel contract for immutable window-tile exports, not graph lowering."""
from pathlib import Path

from kernel_declarations import KernelSpec
from stage_storage import require_integer

KERNEL_SOURCE = Path(__file__).with_name("unary_export_kernel.cc")


def export_kernel_specs(mask, *, core_word, window_rows):
    require_integer(mask, "unary operation mask", minimum=0)
    require_integer(core_word, "producer core word", minimum=0)
    require_integer(window_rows, "saved window rows", minimum=2)
    if mask > 2047 or core_word >= 63:
        raise ValueError("invalid unary export chunk contract")
    return (KernelSpec(
        "unary_export_part", ("c", "a", "b", "part", "rtp", "i32", "i32", "i32"),
        (f"-DUNARY_EXPORT_MASK={mask}", f"-DRTP_CORE={core_word}", f"-DWIN_R={window_rows}",
         "-I" + str(KERNEL_SOURCE.parent),
         "-I" + str(KERNEL_SOURCE.parent.parent / "_native")),
    ),)
