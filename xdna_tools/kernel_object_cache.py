"""Verified, immutable external objects for the shared AIE compiler."""
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import struct
import sys
import tempfile

from .design_sources import design_sources
from .toolchain import cache_root, managed_python, toolchain_id


# A single atomic record binds the size and checksum to the cache key.
_RECORD = struct.Struct('!32sQ32s')


def _atomic_write(path, payload):
    output = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.object-', delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class KernelObjectCache:
    def __init__(self, root, designs, compiler_id, toolchain_root=None):
        self.root = Path(root)
        self.designs = Path(designs).resolve()
        self.compiler_id = compiler_id
        self.toolchain_root = toolchain_root
        # Conservatively invalidate on any catalogue-declared C/C++ input
        # change, including conditional and transitive headers. Python edits
        # don't invalidate unchanged translation units and effective flags.
        self.inputs = tuple(dict.fromkeys(p.resolve() for p in design_sources(self.designs, 'shared_program')
                                         if p.suffix in ('.cc', '.h', '.hpp', '.c', '.inc')))

    def _key(self, source, flags, includes, target):
        header = (self.compiler_id, os.path.relpath(source, self.designs), flags, includes, target)
        digest = sha256(json.dumps(header).encode())
        for path in self.inputs:
            digest.update(os.path.relpath(path, self.designs).encode() + b'\0')
            digest.update(sha256(path.read_bytes()).digest())
        return digest.digest()

    def stage(self, kernel, work, target, compile_kernel):
        source = getattr(kernel, '_source_file', None)
        if (not source or Path(source).resolve() not in self.inputs or getattr(kernel, '_symbol_prefix', None) or
                getattr(kernel, '_use_chess', False)):
            return compile_kernel(kernel, str(work), target)
        source = Path(source).resolve()
        flags, includes = tuple(kernel._compile_flags), tuple(kernel._include_dirs)
        if self.toolchain_root is not None:
            # Additional include paths or compiler options can introduce
            # inputs outside the declared sources and the pinned toolchain.
            paths = (*includes, *(f[2:] for f in flags if f.startswith('-I')))
            if (any(not f.startswith(('-O', '-D', '-U', '-I')) for f in flags) or
                    any(not Path(p).is_absolute() or not Path(p).resolve().is_relative_to(self.toolchain_root) for p in paths)):
                return compile_kernel(kernel, str(work), target)
        key = self._key(source, flags, includes, target)
        entry = self.root / key.hex()
        self.root.mkdir(parents=True, exist_ok=True)
        destination = Path(work) / kernel.object_file_name
        with entry.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            payload = None
            try:
                record = entry.read_bytes()
                if len(record) >= _RECORD.size:
                    stored_key, size, checksum = _RECORD.unpack_from(record)
                    candidate = record[_RECORD.size:]
                    if stored_key == key and size == len(candidate) and size and sha256(candidate).digest() == checksum:
                        payload = candidate
            except FileNotFoundError:
                pass
            if payload is not None:
                if key != self._key(source, flags, includes, target):
                    raise RuntimeError('external kernel inputs changed while waiting for the cached object')
                # Do not hardlink the cache to a compiler-owned workspace.
                _atomic_write(destination, payload)
                return
            # IRON skips existing output files. Never let a stale/partial job
            # output seed a missing or damaged cache entry.
            destination.unlink(missing_ok=True)
            compile_kernel(kernel, str(work), target)
            payload = destination.read_bytes()
            if not payload:
                raise RuntimeError(f'empty external kernel object: {destination}')
            if key != self._key(source, flags, includes, target):
                raise RuntimeError('external kernel inputs changed during compilation')
            _atomic_write(entry, _RECORD.pack(key, len(payload), sha256(payload).digest()) + payload)


def managed_kernel_cache(designs, peano):
    """Only trust the toolchain stamp in the managed compiler environment."""
    python = managed_python()
    if python is None or Path(sys.prefix).resolve() != python.parent.parent.resolve():
        return None
    prefix = Path(sys.prefix).resolve()
    if not Path(peano).resolve().is_relative_to(prefix) or any(os.environ.get(name) for name in (
            'CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'COMPILER_PATH', 'GCC_EXEC_PREFIX')):
        return None
    return KernelObjectCache(cache_root() / 'external-objects-v1', designs, toolchain_id(), prefix)
