"""Build the compact transposed split's two-drain hardware fixture with IRON."""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'xdna_train/_designs')]
from compact_phase_split import CompactPhaseSplit, compact_phase_split_engine, emit_compact_phase_split
from program_catalogue import STREAM_ABI
from shared_program import build_program_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for batch in (8, 16):
        shape = CompactPhaseSplit(batch, 128, 128)
        region = STREAM_ABI['completion']['region_bytes']
        completion = STREAM_ABI['completion']['bytes']
        argsizes = (region, region, region, region, region + completion)
        types = tuple(np.ndarray[(size,), np.dtype[np.int8]] for size in argsizes)

        def emit(program, dma, source, _, padded, compact, marker):
            emit_compact_phase_split(program, dma, source, padded, compact, marker, shape)

        built = build_program_stream(args.output / f'b{batch}', (compact_phase_split_engine(),),
                                     types, emit, shape.key)
        print(shape.key, built, flush=True)


if __name__ == '__main__':
    main()
