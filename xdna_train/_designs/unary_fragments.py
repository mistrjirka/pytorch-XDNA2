"""Kernel contract for immutable window-tile exports, not graph lowering."""
from pathlib import Path

from kernel_declarations import KernelSpec
from stage_storage import require_integer

KERNEL_SOURCE = Path(__file__).with_name("unary_export_kernel.cc")


def export_kernel_specs(mask, *, core_word, window_rows, compact_word=None):
    require_integer(mask, "unary operation mask", minimum=0)
    require_integer(core_word, "producer core word", minimum=0)
    require_integer(window_rows, "saved window rows", minimum=2)
    if mask > 4095 or core_word >= 63 or (mask & (1024 | 2048) and (window_rows < 128 or window_rows % 2)):
        raise ValueError("invalid unary export chunk contract")
    flags=("-Oz", f"-DUNARY_EXPORT_MASK={mask}", f"-DRTP_CORE={core_word}", f"-DWIN_R={window_rows}",
           "-I" + str(KERNEL_SOURCE.parent),
           "-I" + str(KERNEL_SOURCE.parent.parent / "_native"))
    if compact_word is not None and mask & 16:
        flags += (f'-DRTP_COMPACT_EXPORT={compact_word}',)
    specs=(KernelSpec("unary_export_part", ("c", "a", "b", "part", "rtp", "i32", "i32", "i32"), flags),)
    if mask & 2048:
        specs+=(KernelSpec("unary_export_saved_input", ("a", "b"), (*flags,"-DUNARY_SAVED_INPUT_ONLY")),)
    return specs
