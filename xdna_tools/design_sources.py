"""Source dependencies of compiler entry points, without importing their runtimes."""
from pathlib import Path


# Keep the old entry-point/kernel ordering for families without extracted
# modules, so unrelated design caches stay valid. Add every transitive local
# import here: omitting one can run new instruction streams on stale code.
_DESIGN_MODULES = {
    "conv3x3w": ("dma_tasks.py", "engine_catalogue.py", "program_resources.py", "window_dataflow.py",
                 "window_kernels.py", "window_program.py", "window_worker.py"),
}


def design_sources(directory: Path, name: str) -> tuple[Path, ...]:
    return tuple(directory / source for source in
                 (f"{name}.py", f"{name}_kernel.cc", *_DESIGN_MODULES.get(name, ())))
