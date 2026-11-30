#!/usr/bin/env python3
"""Inject a whole-step image or selected-stream failure without changing the cache."""
import argparse
import os
from pathlib import Path
import tempfile

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')
import torch

from xdna_tools.design_sources import program_source_identity
from xdna_tools.toolchain import cache_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('failure', choices=('image', 'stream'))
    parser.add_argument('--verified-image', type=Path,
                        help='verified halfword_copy image directory for the stream-failure case')
    args = parser.parse_args()
    if args.failure == 'stream' and args.verified_image is None:
        parser.error('stream failure requires --verified-image')

    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    from xdna_train.device import _C

    # Allocate first so the only work after injection is the zero under test.
    value = torch.ones(257, dtype=torch.bfloat16).to('xdna')
    xdna_train.synchronize()
    designs = Path(xdna_train.__file__).parent / '_designs'
    source = program_source_identity(designs)
    with tempfile.TemporaryDirectory(dir=cache_root(), prefix='selection-failure-') as temp:
        root = Path(temp)
        if args.failure == 'stream':
            image = args.verified_image.resolve(strict=True)
            assert image.parent.name == source, (image, source)
            target = root / source / image.name
            target.mkdir(parents=True)
            # The solver can reuse this image; there are no stream files in
            # the isolated cache and the compiler refuses to build them.
            for name in ('program.outcome', 'program.xclbin', 'program.resources.json'):
                (target / name).symlink_to((image / name).resolve(strict=True))
        _C.configure_program_compiler(str(root), source, ['/bin/false'])
        _C.reset_fallback_stats()
        _C.record_program_streams(True)
        try:
            value.zero_()
            xdna_train.synchronize()
        except RuntimeError as error:
            message = str(error)
        else:
            raise AssertionError('zero_ returned instead of propagating the selected-program failure')
        streams = _C.record_program_streams(False)
        fallbacks = dict(_C.fallback_stats())
        placements = dict(_C.host_placement_stats())
        print(message, flush=True)
        if args.failure == 'image':
            assert 'XDNA whole-step image selection failed; schedule=' in message, message
        else:
            assert 'XDNA selected-stream build/validation failed; image=' in message, message
            assert 'first=halfword_copy:z_516' in message, message
        assert not streams and not fallbacks and not placements, (streams, fallbacks, placements)


if __name__ == '__main__':
    main()
