"""Kernel contract for immutable window-tile exports, not graph lowering."""
from pathlib import Path

from kernel_declarations import KernelSpec
from stage_storage import require_integer

KERNEL_SOURCE = Path(__file__).with_name("unary_export_kernel.cc")


def export_kernel_specs(mask, *, core_word, passes_word, group_rows):
    require_integer(mask, "unary operation mask", minimum=0)
    require_integer(core_word, "producer core word", minimum=0)
    require_integer(passes_word, "producer passes word", minimum=0)
    require_integer(group_rows, "producer group rows", minimum=64)
    if mask > 7 or max(core_word, passes_word) >= 63 or core_word == passes_word or group_rows % 64:
        raise ValueError("invalid unary export chunk contract")
    return (KernelSpec(
        "unary_export_part", ("c", "b", "part", "b", "i32", "i32", "i32"),
        (f"-DUNARY_EXPORT_MASK={mask}", f"-DRTP_CORE={core_word}",
         f"-DRTP_NPASS={passes_word}", f"-DGROUP_OUT={group_rows}",
         "-I" + str(KERNEL_SOURCE.parent),
         "-I" + str(KERNEL_SOURCE.parent.parent / "_native")),
    ),)
