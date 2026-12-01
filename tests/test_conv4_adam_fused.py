"""Check resident K4 ownership and scatter against the existing pack recipe."""
from itertools import product
import unittest

from conv4_adam_fused import (CHUNK, MAP_BYTES, MISSING, ROWS, SLICE_BYTES, STATE_WORDS, WAVES_RTP,
                              Conv4AdamFused, drain_runs, engine)
from shared_program import place_program
from flat_weight_pack import weight_pack_tiles


class TestConv4AdamFused(unittest.TestCase):
    def test_wave_rtps_do_not_overlap_dispatch_selector(self):
        layout = place_program((engine(),))
        self.assertGreater(layout.selector, WAVES_RTP)

    def test_joint_update_image_declares_each_common_kernel_once(self):
        try:
            from aie.dialects.aie import AIEDevice, device
            from aie.extras.context import mlir_mod_ctx
        except ImportError:
            self.skipTest('requires the pinned IRON compiler Python')
        from shared_engines import optimizer_engine
        from shared_program import emit_program

        layout = place_program((optimizer_engine(), engine()), stack_bytes=64)
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def image():
                emit_program(layout)
            self.assertTrue(ctx.module.operation.verify())
            ir = str(ctx.module)
            for symbol in ('adam_chunk', 'adam_params', 'pack_half', 'pack_resident_four'):
                self.assertEqual(ir.count(f'func.func private @{symbol}('), 1, symbol)

    def test_pointwise_projection_matches_legacy_objects(self):
        for cin, cout, mode, directions, dslot in (
                (32, 1, 0, 3, 10), (64, 3, 0, 3, 9), (64, 128, 1, 1, 10),
                (128, 256, 1, 1, 10), (256, 512, 1, 1, 10), (512, 100, 0, 3, 10)):
            with self.subTest(cin=cin, cout=cout, mode=mode, directions=directions, dslot=dslot):
                spec = Conv4AdamFused(cin, cout, mode, directions=directions, kernel=1, dx_slot=dslot)
                spec.controls()
                actual = {}
                for band in spec.scheduled_bands(8):
                    for part in band.slices:
                        for row in range(4):
                            lanes = tuple(None if at == MISSING else band.chunks[at // CHUNK] * CHUNK + at % CHUNK
                                          for at in part.sources[row::4])
                            key = (part.direction, part.destination + 9 * row)
                            self.assertNotIn(key, actual)
                            actual[key] = lanes
                expected = {}
                for direction, recipe in enumerate(spec.recipes):
                    if not directions & (1 << direction):
                        continue
                    layout = recipe.object_layout()
                    n, k = (cin, cout) if direction else (cout, cin)
                    for tile in weight_pack_tiles(cin, cout, 1, bool(direction)):
                        for record in tile.records:
                            dest = layout.band_offset(record)
                            for row in range(record.length // 9):
                                ni = record.n + row
                                def source(ki):
                                    if ni >= n or ki >= k:
                                        return None
                                    return ki * cin + ni if direction else ni * cin + ki
                                lanes = tuple(source(record.k_group * 8 + lane) for lane in range(8))
                                expected[direction, dest + 9 * row] = lanes
                self.assertEqual(actual, expected)

    def test_forward_pointwise_uses_every_adam_row_when_records_fill_the_array(self):
        for cin, cout in ((64, 512), (128, 256), (256, 512), (512, 128)):
            with self.subTest(cin=cin, cout=cout):
                spec = Conv4AdamFused(cin, cout, 1, directions=1, kernel=1)
                bands = spec.scheduled_bands(8)
                self.assertEqual(len(bands) % 8, 0)
                self.assertTrue(all(len(band.chunks) == ROWS for band in bands))
                self.assertEqual([i for band in bands for i in band.chunks], list(range(spec.chunks)))

    def test_ragged_pointwise_scatters_fit_with_state_in_the_same_bank(self):
        spec = Conv4AdamFused(512, 100, 0, kernel=1)
        band = spec.bands[0]
        rows = spec.worker_rows(band)
        self.assertCountEqual([part for row in rows for part in row], band.slices)
        self.assertTrue(all(rows))
        self.assertEqual(sum(sum(1 for _ in drain_runs(row)) for row in rows), 11)
        for row in rows:
            destinations = [(d, start + sum(i*step for i, (_, step) in zip(indices, dims[:-1], strict=True)) + j)
                            for d, start, dims in drain_runs(row)
                            for indices in product(*(range(n) for n, _ in dims[:-1]))
                            for j in range(0, dims[-1][0], SLICE_BYTES)]
            self.assertEqual(destinations, [(s.direction, s.destination) for s in row])

    def test_reference_sources_and_destinations(self):
        for cin, cout, components, chunks, mode, directions in (
                (3, 32, 1, 2, 7, 3), (32, 64, 8, 4, 7, 3), (64, 128, 16, 8, 7, 3),
                (3, 32, 1, 2, 1, 2), (32, 64, 8, 4, 3, 3), (64, 128, 16, 8, 3, 3)):
            with self.subTest(cin=cin, cout=cout, mode=mode, directions=directions):
                spec = Conv4AdamFused(cin, cout, mode, reverse_bias=1, directions=directions)
                self.assertEqual(len(spec.bands), components)
                self.assertEqual(max(len(b.chunks) for b in spec.bands), chunks)
                self.assertEqual(sorted(i for b in spec.bands for i in b.chunks), list(range(spec.chunks)))
                maps = spec.controls()
                actual = {}
                for i, b in enumerate(spec.bands):
                    for row, slices in enumerate(b.workers()):
                        scattered = [(d, start + sum(i*step for i, (_, step) in zip(indices, dims[:-1], strict=True)) + j)
                                     for d, start, dims in drain_runs(slices)
                                     for indices in product(*(range(n) for n, _ in dims[:-1]))
                                     for j in range(0, dims[-1][0], SLICE_BYTES)]
                        self.assertEqual(scattered, [(s.direction, s.destination) for s in slices])
                        self.assertLessEqual(sum(len(s.sources) * 2 for s in slices), MAP_BYTES)
                        for j, part in enumerate(slices):
                            indices = maps[i, row, j*32:(j+1)*32].tolist()
                            self.assertEqual(indices, list(part.sources))
                            self.assertNotIn((part.direction, part.destination), actual)
                            actual[part.direction, part.destination] = tuple(
                                None if at == MISSING else b.chunks[at//CHUNK]*STATE_WORDS + 2*CHUNK + at%CHUNK
                                for at in indices)
                expect = {}
                for d, recipe in enumerate(spec.recipes):
                    if not directions & (1 << d):
                        continue
                    taps = recipe.mapped_taps()
                    for tile in recipe.mapping.tiles(taps):
                        at = recipe.object_layout().band_offset(tile.records[0])
                        offsets = {p.target-160+j: p.source+j for p in tile.inputs for j in range(p.values)}
                        for b in range(4):
                            expect[d, at+b*SLICE_BYTES] = tuple(offsets.get(tile.indices[k*16+4*b+n])
                                                                for k in range(8) for n in range(4))
                self.assertEqual(actual, expect)


if __name__ == '__main__':
    unittest.main()
