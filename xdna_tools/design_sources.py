"""Source dependencies of compiler entry points, without importing their runtimes."""
from pathlib import Path


# Keep the old entry-point/kernel ordering for families without extracted
# modules, so unrelated design caches stay valid. Add every transitive local
# import here: omitting one can run new instruction streams on stale code.
_DESIGN_MODULES = {
    "conv3x3w": ("dma_tasks.py", "engine_catalogue.py", "kernel_declarations.py", "program_build.py",
                 "program_resources.py", "window_dataflow.py", "window_fragments.py", "window_kernels.py",
                 "window_program.py", "window_worker.py"),
    "conv3x3w_dw": ("core_stages.py", "dw_engine.py", "kernel_declarations.py", "program_build.py", "program_resources.py"),
    "adam": ("adam_engine.py", "core_stages.py", "kernel_declarations.py", "program_build.py", "program_resources.py"),
}


for _family, _modules in _DESIGN_MODULES.items():
    _DESIGN_MODULES[_family] = tuple(dict.fromkeys((*_modules, "program_catalogue.py", "engine_catalogue.py")))


# Programs without a kernel file of their own list every source.
_PROGRAM_SOURCES = {
    "window_shared": ("conv3x3w.py", "conv3x3w_kernel.cc", *_DESIGN_MODULES["conv3x3w"],
                      "arena_port.py", "broadcast_split_dataflow.py", "dma_program.py", "dma_resources.py",
                      "split_transfers.py", "stage_storage.py", "window_stage.py", "stage_barriers.py", "window_stream.py",
                      # Tagged output exports, loaded when a selection requests them.
                      "window_output.py", "window_output_control.cc", "unary_fragments.py", "unary_export_kernel.cc",
                      "unary_math.h", "unary_bits.h", "unary_tile_geometry.h", "channel_reduction.h", "channel_reduction_bits.h", "log_sigmoid.h", "channel_placement.h", "../_native/unary_export_packet.h"),
    "weight_update": ("adam.py", "adam_engine.py", "adam_kernel.cc", "arena_port.py", "broadcast_split_dataflow.py",
                      "conv3x3w_dw.py", "conv3x3w_dw_kernel.cc", "core_stages.py", "dma_program.py",
                      "dma_resources.py", "dw_engine.py", "kernel_declarations.py", "program_build.py",
                      "program_resources.py", "split_transfers.py", "stage_storage.py", "program_catalogue.py", "engine_catalogue.py"),
}

# The generic image can contain any registered engine. Source identity and
# stream ABI include the complete adapter/compiler dependency set.
_PROGRAM_SOURCES["shared_program"] = tuple(dict.fromkeys((
    "shared_engines.py", "program_catalogue.py", "program_streams.py", "program_outcome.py", "window_shared.py", *_PROGRAM_SOURCES["window_shared"],
    "weight_update.py", *_PROGRAM_SOURCES["weight_update"])))


def design_sources(directory: Path, name: str) -> tuple[Path, ...]:
    if name in _PROGRAM_SOURCES:
        return tuple(directory / source for source in (f"{name}.py", *_PROGRAM_SOURCES[name]))
    return tuple(directory / source for source in
                 (f"{name}.py", f"{name}_kernel.cc", *_DESIGN_MODULES.get(name, ())))


def program_source_identity(directory: Path) -> str:
    """One source/toolchain identity for native requests and compiler results."""
    import hashlib
    from .toolchain import toolchain_id

    digest = hashlib.sha256(toolchain_id().encode())
    for path in design_sources(directory, "shared_program"):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]
