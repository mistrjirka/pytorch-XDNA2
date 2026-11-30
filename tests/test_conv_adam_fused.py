"""Host coverage for the fused native tiled K3 Adam transport plan, without hardware."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from adam import CHUNK, HALF, IN_OBJ
from conv_adam_fused import COLUMN_CHUNKS, COLS, QUAD, ConvAdamFused
from dense_weight_pack import MAX_ITER, MAX_STRIDE

INPUT_WORDS = IN_OBJ // 2


def configs():
    # (cin, cout, f_obs, d_obs) mirroring run_conv_adam_fused_hw.py plus a
    # wide-cout case. All satisfy the native tiled K3 admission rule.
    return ((128, 128, 20, 20), (256, 128, 40, 20), (128, 256, 20, 40))


def pmv_quads(transfer, count):
    """Quad starts a PMV drain transfer covers, expanding the replay axis."""
    dims = transfer.dimensions
    if count > 1:
        (replay, step), dims = dims[0], dims[1:]
        assert replay == count
    else:
        step = 0
    base = (transfer.offset - CHUNK) // INPUT_WORDS
    assert (transfer.offset - CHUNK) % INPUT_WORDS == 0
    return [base + k * step // INPUT_WORDS for k in range(count)]


class TestConvAdamFused(unittest.TestCase):
    def test_quad_coverage_and_no_alias(self):
        for cin, cout, f_obs, d_obs in configs():
            with self.subTest(cin=cin, cout=cout):
                spec = ConvAdamFused(cin, cout, f_obs, d_obs)
                self.assertEqual(spec.chunks, cin // 64 * cout // 128 * 72)
                fwd, dx = spec.destinations()
                for halves, extent in ((fwd, spec.pack_plan['F']), (dx, spec.pack_plan['D'])):
                    self.assertEqual(set(halves), set(range(0, spec.chunks, QUAD)))
                    self.assertEqual(len(set(halves.values())), len(halves))
                    for dest in halves.values():
                        self.assertGreaterEqual(dest, 0)
                        self.assertLessEqual(dest, extent - HALF)

    def test_pack_extents_inside_relocation_region(self):
        from program_catalogue import STREAM_ABI
        region = STREAM_ABI['completion']['region_bytes']
        for cin, cout, f_obs, d_obs in configs():
            with self.subTest(cin=cin, cout=cout):
                plan = ConvAdamFused(cin, cout, f_obs, d_obs).pack_plan
                self.assertLess(max(plan['F'], plan['D']), region)

    def test_key_and_chunk_counts(self):
        spec = ConvAdamFused(128, 128, 20, 20)
        self.assertEqual(spec.key, 'conv_adam_i128_o128_f20_d20_s10_a0_b0')
        self.assertEqual(spec.chunks, 144)
        self.assertGreaterEqual(spec.state_chunks, spec.chunks)
        self.assertEqual((spec.state_chunks - spec.chunks) % COLUMN_CHUNKS, 0)

    def test_column_template_shape(self):
        spec = ConvAdamFused(128, 128, 20, 20)
        dest = spec.destinations()
        plain, mapped = spec.column(0), spec.column(0, dest)
        self.assertEqual(len(plain.output), COLUMN_CHUNKS // QUAD)
        self.assertEqual(len(mapped.output), 3 * COLUMN_CHUNKS // QUAD)
        self.assertEqual(plain.pmv, mapped.pmv)
        self.assertEqual(len(plain.gradient), 0)

    def test_waves_cover_every_quad_once_within_dma_bounds(self):
        for cin, cout, f_obs, d_obs in configs():
            with self.subTest(cin=cin, cout=cout):
                spec = ConvAdamFused(cin, cout, f_obs, d_obs)
                seen = []
                waves = 0
                for group in spec.waves():
                    self.assertLessEqual(len(group), COLS)
                    for column in group:
                        self.assertGreaterEqual(column.count, 1)
                        self.assertLessEqual(column.count, MAX_ITER)
                        for transfer in (*column.pmv, *column.output):
                            self.assertLessEqual(len(transfer.dimensions), 4)
                            for n, step in transfer.dimensions:
                                self.assertGreater(n, 0)
                                self.assertLessEqual(step, MAX_STRIDE)
                        drains = column.output[::3]
                        self.assertEqual(len(drains), COLUMN_CHUNKS // QUAD)
                        for drain in drains:
                            seen.extend(pmv_quads(drain, column.count))
                        waves += 1
                self.assertGreater(waves, 0)
                self.assertEqual(sorted(seen), list(range(0, spec.chunks, QUAD)))

    def test_padding_covers_only_the_worker_tail(self):
        for cin, cout, f_obs, d_obs in configs():
            with self.subTest(cin=cin, cout=cout):
                spec = ConvAdamFused(cin, cout, f_obs, d_obs)
                starts = []
                for column in spec.padding():
                    self.assertEqual(len(column.output), COLUMN_CHUNKS // QUAD)
                    self.assertEqual(column.gradient, ())
                    for drain in column.output:
                        starts.extend(pmv_quads(drain, column.count))
                self.assertEqual(sorted(starts), list(range(spec.chunks, spec.state_chunks, QUAD)))


if __name__ == '__main__':
    unittest.main()
