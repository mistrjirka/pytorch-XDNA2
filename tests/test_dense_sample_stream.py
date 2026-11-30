"""Host-only descriptor interpretation; no package initialization, build or AIE.

This models the kernel's simple bit copies, not linked code or DMA lowering.
"""
from array import array
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train' / '_designs'))
from dense_sample_stream import BRIDGE, FINAL_WORD, GROUP, ZERO, SampleStream, ceil, fit_step, words


def addresses(rect):
    for indices in product(*(range(n) for n, _ in rect.dims)):
        yield rect.offset + sum(i * step for i, (_, step) in zip(indices, rect.dims))


def interpret(spec, source, poison=0xcafe):
    target = array('H', [poison]) * (spec.extent if spec.inverse else spec.sample_extent)
    written = bytearray(len(target))
    for w in spec.waves():
        mode, records, in_pitch, out_pitch, live, shift = w.params
        reads = [iter(addresses(r)) for r in w.inputs]
        out = iter(addresses(w.output))
        for _ in range(w.count):
            for _ in range(records):
                ins = [[source[next(rd)] for _ in range(in_pitch)] for rd in reads]
                if mode == ZERO:
                    lanes = [0] * out_pitch
                elif mode == BRIDGE:
                    lanes = [ins[0][0], ins[1][0]]
                elif mode == FINAL_WORD:
                    lanes = [ins[0][0], 0]
                else:
                    lanes = ins[0][shift:shift + live] + [0] * (out_pitch - live)
                for lane in lanes:
                    addr = next(out)
                    if written[addr]:
                        raise AssertionError(f'duplicate write to {addr}')
                    written[addr] = 1
                    target[addr] = lane
        if next(out, None) is not None or any(next(rd, None) is not None for rd in reads):
            raise AssertionError('worker does not consume its descriptor')
    return target, written


def bits(i):
    return (i * 17 + 0x7fc1) & 0xffff


def compact(batch, k, ch):
    return SampleStream(0, batch, k, 1, 1, ch, 0, 0, 0, 0, words(batch * k), 0)


def raster(b, c, h, w, alignment=128):
    rs = 64 if c <= 64 else 128
    wp = w + 2
    bs = (b * (h + 2) * wp + wp + 8) * rs
    sc = ceil(h * w * ceil(c, 64) * 64, alignment) * alignment
    return SampleStream(1, b, c, h, w, sc, wp, rs, bs, (wp + 1) * rs, ceil(c, rs) * bs, 0)


def raster_address(s, b, y, x, c):
    plane, within = divmod(c, s.row_stride)
    return s.base + plane * s.block_stride + ((b * (s.height + 2) + y) * s.wp + x) * s.row_stride + within


class TestSampleStream(unittest.TestCase):
    def test_compact_roundtrip(self):
        for b, k in ((1, 1), (2, 1), (3, 63), (65, 65), (3, 1985), (4, 2050), (1025, 65)):
            with self.subTest(b=b, k=k):
                spec = compact(b, k, ceil(k, 128) * 128)
                plain = array('H', (bits(i) for i in range(spec.extent)))
                packed, seen = interpret(spec, plain)
                self.assertNotIn(0, seen)
                expected = array('H', [0]) * len(packed)
                for r in range(b):
                    for c in range(k):
                        expected[spec.at(r // GROUP, r % GROUP, c // 64) + c % 64] = plain[r * k + c]
                self.assertEqual(packed, expected)
                restored, seen = interpret(replace(spec, inverse=1), packed)
                self.assertNotIn(0, seen)
                self.assertEqual(restored[:b * k], plain[:b * k])
                self.assertEqual(list(restored[b * k:]), [0] * (b * k % 2))

    def test_multiplane_raster_tail_and_halo(self):
        spec = raster(3, 193, 2, 3, alignment=512)
        plain = array('H', [0x55aa]) * spec.extent  # dirty source halo and channel holes
        output_expected = array('H', [0xcafe]) * spec.extent
        packed_expected = array('H', [0]) * spec.sample_extent
        physical_pixel_chunks = ceil(spec.channels, 64)
        for b, y, x in product(range(spec.batch), range(spec.height), range(spec.width)):
            for c in range(256):
                p = raster_address(spec, b, y, x, c)
                if c < spec.channels:
                    ci = (y * spec.width + x) * physical_pixel_chunks * 64 + c
                    plain[p] = bits(p)
                    packed_expected[spec.at(0, b, ci // 64) + ci % 64] = plain[p]
                    output_expected[p] = plain[p]
                else:
                    output_expected[p] = 0
        packed, seen = interpret(spec, plain)
        self.assertNotIn(0, seen)
        self.assertEqual(packed, packed_expected)
        unpacked, _ = interpret(replace(spec, inverse=1), packed)
        self.assertEqual(unpacked, output_expected)

    def test_wide_512_plane_geometry(self):
        # Count payload and check exact valid-pixel offset correspondence
        # without materializing a whole padded 1024-row activation buffer.
        spec = raster(3, 512, 7, 7)
        count = 0
        for wave in spec.waves():
            if not wave.inputs:
                continue
            for a, b in zip(addresses(wave.inputs[0]), addresses(wave.output), strict=True):
                chunk, rowlane = divmod(b, 1024 * 64)
                row, lane = divmod(rowlane, 64)
                pixel, c = divmod(chunk, 8)
                y, x = divmod(pixel, 7)
                self.assertEqual(a, raster_address(spec, row, y, x, c * 64 + lane))
                count += 1
        self.assertEqual(count, 3 * 512 * 7 * 7)

    def test_word_aligned_shim_dimensions(self):
        cases = (
            SampleStream(1, 2, 512, 7, 7, 25088, 9, 128, 550912, 1280, 2203648, 0),
            SampleStream(1, 2, 192, 1, 1, 256, 3, 128, 550144, 512, 1100288, 0),
            compact(3, 1985, 2048),
        )
        for spec, inverse in product(cases, (0, 1)):
            for wave in replace(spec, inverse=inverse).waves():
                for rect in (*wave.inputs, wave.output):
                    self.assertEqual(rect.offset % 2, 0)
                    self.assertEqual(rect.length % 2, 0)
                    for axis, (count, stride) in enumerate(rect.dims[:-1]):
                        if (axis, count, stride) == (0, 1, 0):
                            continue
                        self.assertTrue(fit_step(stride), (axis, count, stride))
                    self.assertEqual(rect.dims[-1][1], 1)

    def test_declines_out_of_bounds_and_overlapping_planes(self):
        spec = raster(3, 129, 2, 3)
        with self.assertRaises(ValueError):
            replace(spec, block_stride=128)
        with self.assertRaises(ValueError):
            replace(spec, extent=64)
        with self.assertRaises(ValueError):
            replace(spec, base=1)
        with self.assertRaises(ValueError):
            replace(compact(1, 3, 64), extent=3)


if __name__ == '__main__':
    unittest.main()
