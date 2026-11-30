"""Pure host oracle for next-image projected dX word ownership and BF16 bits."""
from array import array
from dataclasses import replace
from itertools import product
import unittest

from test_dense_sample_stream import compact, raster
from dense_sample_projection import ProjectedEgress


class TestProjectedEgress(unittest.TestCase):
    @staticmethod
    def logical_bits(b, j):
        return ((0x8000, 0x7FC1, 0xFF80, 0)[j] if j < 4 else (b * 19 + j * 117) & 0xffff)

    def packed(self, m):
        # Construct using the forward-fold definition, independent of inverse
        # destination addressing. Poison all holes and final sample rows.
        data = array('H', [0xEA7A]) * m.source_extent
        k = m.logical_columns
        c, p = m.source_channels, m.source_pixels
        for r in range(m.plain.batch):
            for j in range(k):
                physical = (j % p) * ((c + 63) & ~63) + j // p if p else j
                addr = ((r // 1024 * (m.source_lanes // 64) + physical // 64) * 1024 + r % 1024) * 64
                data[addr + (physical & 63)] = self.logical_bits(r, j)
        return data

    @staticmethod
    def read(data, lanes):
        values = []
        for lane in lanes:
            if lane is None:
                values.append(0)
            else:
                addr, half = lane
                if addr & 1 or not 0 <= addr < len(data) - 1 or not 0 <= half < 2:
                    raise AssertionError('illegal source word')
                values.append(data[addr + half])
        return values

    def test_compact_odd_rows_and_group_transition(self):
        b, k = 1025, 15
        m = ProjectedEgress(replace(compact(b, k, 128), inverse=1), 5, 3, 256)
        data = self.packed(m)
        result = [v for d in range(0, m.plain.extent, 2) for v in self.read(data, m.compact_word(d))]
        expected = [self.logical_bits(r, j) for r, j in product(range(b), range(k))] + [0]
        self.assertEqual(result, expected)

    def test_raster_projected_and_logical_source(self):
        p = replace(raster(2, 193, 3, 5), inverse=1)
        # Source H*W=193 and target H*W=15, so raster neighbours may not
        # share a source chunk or a source word. Also test plain -> raster.
        for c, pixels, lanes in ((15, 193, 12416), (0, 0, 2944)):
            with self.subTest(source=(c, pixels, lanes)):
                m = ProjectedEgress(p, c, pixels, lanes)
                data = self.packed(m)
                actual = array('H', [0xAAB9]) * p.extent
                expected = actual[:]
                seen = set()
                for b, y, x in product(range(p.batch), range(p.height), range(p.width)):
                    for ch in range(0, 256, 2):
                        off, halves = m.raster_word(b, y, x, ch)
                        self.assertEqual(off % 2, 0)
                        self.assertNotIn(off, seen)
                        seen.add(off)
                        actual[off:off + 2] = array('H', self.read(data, halves))
                    for ch in range(256):
                        off = (p.base + (ch // 128) * p.block_stride + ch % 128 +
                               ((b * (p.height + 2) + y) * p.wp + x) * 128)
                        expected[off] = self.logical_bits(b, ch * p.height * p.width + y * p.width + x) if ch < p.channels else 0
                self.assertEqual(actual, expected)

    def test_reject_wrong_orders_and_destination_words(self):
        p = replace(compact(3, 15, 64), inverse=1)
        for c, pixels, lanes in ((3, 3, 256), (0, 3, 256), (5, 3, 128)):
            with self.assertRaises(ValueError):
                ProjectedEgress(p, c, pixels, lanes)
        m = ProjectedEgress(p, 5, 3, 256)
        with self.assertRaises(ValueError):
            m.compact_word(1)
        with self.assertRaises(ValueError):
            m.raster_word(0, 0, 0, 0)


if __name__ == '__main__':
    unittest.main()
