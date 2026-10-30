"""Build a verified code image once, then lower its shape-specific streams.

The bootstrap lock covers only the image build. Stream-only builds run in
parallel once it exists. Metadata is written before the image is published,
so a failed resource check cannot leave a loadable unverified program.
"""
import fcntl
from pathlib import Path
import shutil

from program_resources import write_code_resources


def _compile_stream(design, instruction_path, work):
    from aie.utils.compile.utils import compile_mlir_module

    work.mkdir(parents=True, exist_ok=True)
    # Allocation flags affect runtime-parameter addresses even without core
    # compilation. The stream must use the same allocation as its image.
    compile_mlir_module(design.compilable.generate_mlir(), insts_path=str(instruction_path), work_dir=str(work),
                        options=["--no-compile", "--no-link", *design.compilable.aiecc_flags])


def build_stream(design, out_dir, key, image, *, keep_prj=False, selection=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shared = out / image
    temporary_image = out / f".{key}.xclbin.tmp"
    temporary_stream = out / f".{key}.bin.tmp"
    work = out / f".{key}.xclbin.prj"
    built_stream = False
    if not shared.exists():
        with (out / f".{image}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not shared.exists():
                design.compile(xclbin_path=str(temporary_image), inst_path=str(temporary_stream))
                write_code_resources(work, shared.with_suffix(".resources.json"), shared.stem, selection)
                temporary_image.replace(shared)
                built_stream = True
    if not built_stream:
        if not shared.with_suffix(".resources.json").is_file():
            raise ValueError(f"{shared}: missing resource report; build into a fresh source cache")
        _compile_stream(design, temporary_stream, work)
    if not keep_prj:
        shutil.rmtree(work, ignore_errors=True)
    temporary_stream.replace(out / f"{key}.bin")
    return key
