"""Run one frozen gate fixture with a fail-closed, import-only native loader."""
import os
from pathlib import Path
import runpy
import sys


def main():
    import torch.utils.cpp_extension as extension

    library = Path(os.environ['MAIN7_NATIVE_LIBRARY']).resolve(strict=True)
    if library.stem != os.environ['EXPECTED_NATIVE']:
        raise RuntimeError(f'inconsistent native receipt: {library}')

    # A comparison may explicitly request the current source identity but
    # load a different pinned ABI-compatible arm with the same design source.
    comparison = os.environ.get('MAIN7_COMPARISON_SOURCE_NATIVE')

    def cached_load(name, *, build_directory, **options):
        path = Path(build_directory).resolve() / f'{name}.so'
        requested = (library.parent.parent / comparison / f'{comparison}.so') if comparison else library
        if path != requested or not library.is_file():
            raise RuntimeError(f'refusing native rebuild: requested {path}, expected {requested}, pinned {library}')
        return extension._import_module_from_library(library.stem, str(library.parent), True)

    extension.load = cached_load
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name='__main__')
    from xdna_train.device import _C
    if _C is None or Path(_C.__file__).resolve() != library:
        raise RuntimeError(f'fixture did not load pinned native extension {library}')


if __name__ == '__main__':
    main()
