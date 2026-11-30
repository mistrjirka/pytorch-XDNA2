"""Mixed-band Copy raster replay: one stream per op, byte-exact Copy data.

A 195-channel offset cat over a small plane (1-band, 2-band and zero
rasters in one window) replays inside a single halfword_copy stream with
per-raster RTP bands (option b: idle-fenced per-raster RTP patch). The
hardware result must equal the CPU reference byte-for-byte; source and
control buffers are immutable.

--describe emits the stream key and exact options for the image build.
--directory runs the prebuilt stream on hardware (runs in R, not on host).
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from halfword_copy import HalfwordRasterReplay

ROWS = LOGICAL = 64
PITCH = 8
SAMPLE = 32
PHASE = 0

# (dest base, src0 base, src1 base, bands) per raster block.
RASTERS = [
    (0, 1000, -1, [(64, 0, 10, 20)]),
    (16384, 2000, 3000, [(64, 30, 0, 20), (64, 0, 20, 20)]),
    (32768, -1, -1, []),
    (49152, 4000, -1, [(64, 5, 50, 10)]),
]


def _geom(bands):
    parts = [0, 0]
    for stride, src, dst, n in list(bands) + [(0, 0, 0, 0)] * (2 - len(bands)):
        parts += [stride, src, dst, n]
    return f"r,{ROWS},{LOGICAL},{PITCH},{SAMPLE}," + ",".join(map(str, parts)) + ",128,0"


def spec():
    geoms = [_geom(bands) for _, _, _, bands in RASTERS]
    entries = []
    for geom, raster in zip(geoms, RASTERS):
        dest, src0, src1 = raster[:3]
        bands = tuple(map(int, geom.split(',')[6:15]))
        entries.append(",".join(map(str, (dest, src0, src1, -1) + bands)))
    args = f"--halfword-copy {geoms[0]} --raster-replay {len(geoms)}:" + ";".join(entries)
    key = 'halfword_copy_' + geoms[0].replace(',', '_') + f'_R{len(geoms)}_M' + '-'.join(
        '_'.join(geom.split(',')[6:15]) for geom in geoms)
    replay = HalfwordRasterReplay(halfword_copy=geoms[0],
                                  raster_replay=f"{len(geoms)}:" + ";".join(entries))
    assert replay.key == key, f"{replay.key} != {key}"
    assert replay.bands is not None
    return key, {'halfword_copy': geoms[0],
                 'raster_replay': f"{len(geoms)}:" + ";".join(entries)}


def reference(source0, source1, sentinel):
    """Independent logical Copy: bands select source lanes, else zeros.

    Replicates the raster kernel semantics (valid-pixel mask, zero padding)
    without replaying the DMA wave structure.
    """
    dest = [sentinel] * (len(RASTERS) * ROWS * 128)
    for block, (dest_base, src0_base, src1_base, bands) in enumerate(RASTERS):
        for r in range(ROWS):
            p = r
            x, y = p % PITCH, (p % SAMPLE) // PITCH
            valid = p < LOGICAL and x and x + 1 < PITCH and y and y + 1 < SAMPLE // PITCH
            for c in range(128):
                value = 0
                if valid:
                    for i, (stride, src, dst, n) in enumerate(bands):
                        if dst <= c < dst + n:
                            base = src0_base if i == 0 else src1_base
                            value = [source0, source1][0 if i == 0 else 1][(base // 2) + r * stride + src + (c - dst)]
                            break
                dest[(dest_base // 2) + r * 128 + c] = value
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--directory', type=Path)
    args = parser.parse_args()
    key, options = spec()
    if args.describe:
        print(json.dumps([dict(family='halfword_copy', key=key, options=options)]))
        return
    if args.directory is None:
        parser.error('--directory is required for hardware')
    import numpy as np
    from generic_streams import Session, Stream, join

    stream = Stream(args.directory, key)
    if not stream.path.is_file():
        raise RuntimeError('prepare the mixed-band copy key first')
    session = Session({key: stream})
    program = session.program(key)
    sentinel = 0xa55a
    source0 = np.array([(i * 4051 + 0x8000) & 0xffff for i in range(8192)], dtype=np.uint16)
    source1 = np.array([(0x1234 + 3 * i) & 0xffff for i in range(8192)], dtype=np.uint16)
    expected = reference(source0, source1, sentinel)
    nwords = len(RASTERS) * ROWS * 128
    sbo = program.bo(16384)
    obo = program.bo(16384)
    dbo = program.bo(nwords * 2 + 4096)
    marker = program.bo(128)
    program.put(sbo, np.zeros(8192, np.uint16))
    program.put(obo, np.zeros(8192, np.uint16))
    program.put(dbo, np.full(nwords + 2048, sentinel, np.uint16))
    # Absolute replay bases land inside the bound BOs; the stream binds
    # every role at BO base zero (see bind_layout).
    program.put(sbo, source0)
    program.put(obo, source1)
    targets = {0: [(sbo, 0)], 1: [(marker, 0)], 2: [(dbo, 0)], 3: [(obo, 0)], 4: [(marker, 0)]}
    words = program.words(stream, targets, sbo)
    program.dispatch(words, sbo)
    got_full = program.get(dbo, nwords + 2048, np.uint16)
    np.testing.assert_array_equal(got_full[:nwords], np.array(expected, dtype=np.uint16))
    # Source buffers are immutable; dest guards outside the plane are intact.
    np.testing.assert_array_equal(program.get(sbo, 8192, np.uint16), source0)
    np.testing.assert_array_equal(program.get(obo, 8192, np.uint16), source1)
    np.testing.assert_array_equal(got_full[nwords:],
                                  np.full(2048, sentinel, np.uint16))
    print('MIXED BAND COPY HARDWARE OK', flush=True)


if __name__ == '__main__':
    main()
