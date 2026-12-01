"""Simulate shim BD addresses at the dense Adam ABI, without hardware."""
from itertools import islice, product
from pathlib import Path
import sys
import unittest
from importlib.util import find_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from dense_adam_fused import DenseAdamFused, Transfer
from dense_weight_pack import COLS, HALF_WORDS, MAX_ITER, MAX_STRIDE, OBJECT_WORDS, STATE_WORDS


def runs(bd):
    # Collapse only the contiguous suffix, keeping the independent strided
    # axes and iteration. Each yielded interval is a real linear word range.
    dims = list(bd.dimensions)
    words = 1
    while dims and dims[-1][1] == words:
        words *= dims.pop()[0]
    for indices in product(*(range(n) for n, _ in dims)):
        yield bd.offset + sum(i*s for i, (_, s) in zip(indices, dims)), words


class DenseAdamFusedTest(unittest.TestCase):
    def test_ci_row_mapping_exceeds_shim_fields(self):
        # One contiguous PMV interval per state chunk is 1536 words. A
        # ci-row axis and a chunk axis already use the other two ND fields.
        with self.assertRaisesRegex(ValueError, 'shim ND fields'):
            Transfer.counted(1024, ((4, 122880), (8, 2560), (1536, 1)), 3, 20480)
        with self.assertRaisesRegex(ValueError, 'shim ND fields'):
            Transfer.counted(1024, ((4, 122880), (8, 2560), (3, 512), (512, 1)), 3, 20480)

    def test_addresses_and_wave_bound(self):
        for k, o, j, panel in ((25088, 4096, 1, 384), (4096, 4096, 1, 1024),
                               (4096, 128, 1, 1024), (25088, 256, 1, 384),
                               (16640, 640, 1, 384), (128, 32768, 0, 128), (128, 128, 0, 128)):
            with self.subTest(k=k, o=o, j=j, panel=panel):
                spec = DenseAdamFused(k, o, j, panel)
                fp, dp = spec.forward, spec.transposed
                halves = {}
                for a, c in product(range(o//64), range(k//64)):
                    p, f = fp.offsets(a//2, c, a%2)
                    d_p, d = dp.offsets(a, c//2, c%2)
                    self.assertEqual(p, d_p)
                    halves[p] = (f, d)

                expected_waves = 0
                for width in dict.fromkeys(min(panel, o-co) for co in range(0, o, panel)):
                    panels = o//panel if width == panel else 1
                    cap = min(MAX_ITER, (k//128*(o//128)+COLS-1)//COLS)
                    limit = cap if max(width//8*STATE_WORDS, o//64*OBJECT_WORDS) <= MAX_STRIDE else 1
                    runs_needed = (k//128 + limit-1)//limit
                    if k//128 % runs_needed == 0:
                        limit = k//128//runs_needed
                    n, tail = divmod(k//128, limit)
                    pairs = width//128
                    full_jobs = n * panels * pairs
                    tail_jobs = bool(tail) * panels * pairs
                    expected_waves += (full_jobs+COLS-1)//COLS + (tail_jobs+COLS-1)//COLS
                waves = tuple(spec.waves())
                self.assertEqual(len(waves), expected_waves)
                seen = set()
                for wave in waves:
                    self.assertLessEqual(len(wave), COLS)
                    for col in wave:
                        self.assertLessEqual(len(col.pmv)+len(col.gradient)+len(col.output), 16)
                        incoming = [[*runs(bd)] for bd in col.pmv]
                        gs = [[(index, 512) for start, words in runs(bd)
                               for index in range(start, start+words, 512)] for bd in col.gradient]
                        for row in range(4):
                            pmv, f, d = map(runs, col.output[3*row:3*(row+1)])
                            for rep in range(col.count):
                                writes = list(islice(pmv, 4))
                                pos = rep*8+row%2*4
                                self.assertEqual(writes, incoming[row//2][pos:pos+4])
                                p = writes[0][0]
                                self.assertEqual(writes, [(p+STATE_WORDS*i, 1536) for i in range(4)])
                                ordinals = [(addr-1024)//STATE_WORDS for addr, _ in writes]
                                self.assertEqual(gs[row//2][pos:pos+4], [(x*512, 512) for x in ordinals])
                                self.assertNotIn(p, seen)
                                seen.add(p)
                                fw, dw = halves[p]
                                self.assertEqual(next(f), (fw, HALF_WORDS))
                                self.assertEqual(next(d), (dw, HALF_WORDS))
                                self.assertLess(fw+HALF_WORDS-1, fp.output_words)
                                self.assertLess(dw+HALF_WORDS-1, dp.output_words)
                            self.assertIsNone(next(pmv, None))
                            self.assertIsNone(next(f, None))
                            self.assertIsNone(next(d, None))
                self.assertEqual(seen, halves.keys())

    def test_fc1_bisect_isolates_trip_count_and_wave_count(self):
        from run_dense_adam_fused_hw import BISECT

        cases = {'trip64': [64], 'transition': [34, 34, 34],
                 **{f'waves{n}': [4] * n for n in (2, 4, 8, 18)}}
        self.assertEqual(set(BISECT), set(cases))
        for name, shape in BISECT.items():
            spec = DenseAdamFused(*shape)
            waves = list(spec.waves())
            self.assertLess(spec.k * spec.o, 11_000_000)
            self.assertEqual([{column.count for column in wave} for wave in waves],
                             [{count} for count in cases[name]])

    def test_fc1_uses_only_two_panel_banks_without_iteration_tails(self):
        for outputs, wave_count in ((1024, 4), (4096, 16)):
            waves = tuple(DenseAdamFused(25088, outputs, 1, 384).waves())
            self.assertEqual(len(waves), wave_count)
            self.assertTrue(all(len(w) == COLS for w in waves))
            self.assertEqual({c.count for w in waves for c in w}, {49})
            for i in range(COLS):
                shapes = [tuple(t.dimensions for t in (*w[i].pmv, *w[i].gradient, *w[i].output)) for w in waves]
                self.assertEqual(sum(a != b for a,b in zip(shapes,shapes[1:])), 1)

    def test_zoo_shapes_use_all_columns(self):
        for shape in ((25088, 4096, 1, 384), (4096, 4096, 1, 1024),
                      (4096, 128, 1, 1024), (25088, 256, 1, 384)):
            with self.subTest(shape=shape):
                self.assertEqual(len(next(DenseAdamFused(*shape).waves())), COLS)

    @unittest.skipUnless(find_spec('aie'), 'requires pinned IRON')
    def test_shim_bank_ir(self):
        from math import prod
        from subprocess import run
        import aie
        import numpy as np
        from aie.dialects.aie import AIEDevice, DMAChannelDir, device, tile
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from dma_program import DmaFrame, ProgramDma, ResidentDmaWave

        for shape in ((25088, 4096, 1, 384), (4096, 4096, 1, 1024), (25088, 256, 1, 384)):
            spec = DenseAdamFused(*shape)
            with self.subTest(shape=shape), mlir_mod_ctx() as ctx:
                @device(AIEDevice.npu2)
                def array():
                    shim = tile(0, 0)
                    extent = (spec.forward.state_words, spec.k*spec.o//2,
                              spec.forward.state_words, spec.forward.output_words, spec.transposed.output_words)

                    @runtime_sequence(*(np.ndarray[(n,), np.dtype[np.int32]] for n in extent))
                    def sequence(state, gradient, dst, forward, transposed):
                        dma = ProgramDma()
                        def frame(bo, transfer):
                            dims = transfer.dimensions
                            return DmaFrame(bo, prod(n for n, _ in dims[-3:]), transfer.offset, dimensions=dims)

                        bank = ResidentDmaWave(dma)
                        for wave in islice(spec.waves(), 2):
                            col = wave[0]
                            sink = (shim, DMAChannelDir.S2MM, 0, tuple(
                                frame((dst, forward, transposed)[i%3], bd) for i, bd in enumerate(col.output)),
                                col.count-1, True)
                            sources = [(shim, DMAChannelDir.MM2S, ch, tuple(frame(bo, bd) for bd in legs),
                                        col.count-1, False)
                                       for ch, (bo, legs) in enumerate(((state, col.pmv), (gradient, col.gradient)))]
                            bank.launch((sink, *sources), (0,))
                        bank.finish()

                ctx.module.operation.verify()
                opt = Path(aie.__file__).resolve().parents[2] / 'bin/aie-opt'
                lowered = run([opt, '--aie-assign-runtime-sequence-bd-ids', '--aie-dma-tasks-to-npu'], input=str(ctx.module),
                              text=True, capture_output=True)
                self.assertEqual(lowered.returncode, 0, lowered.stderr)
                self.assertEqual(lowered.stdout.count('aiex.npu.writebd'), 16)

    @unittest.skipUnless(find_spec('aie'), 'requires pinned IRON')
    def test_full_stage_ir_including_padding(self):
        import numpy as np
        from aie.dialects.aie import AIEDevice, device
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from collections import Counter
        from dense_adam_fused import REGION_WORDS, dense_optimizer_engine, emit_fused
        from dma_program import ProgramDma
        from dma_resources import DMA_QUEUE_MAX_PASSES
        from program_catalogue import STREAM_ABI
        from shared_program import emit_program, place_program

        for shape in ((128,128,1,384),(25088,256,1,384),(4096,4096,1,1024),(25088,4096,1,384)):
            spec = DenseAdamFused(*shape)
            marker = STREAM_ABI['completion']
            state = spec.forward.state_words
            extents = (state, REGION_WORDS+state//5, state, spec.forward.output_words,
                       REGION_WORDS+marker['bytes']//4)
            with self.subTest(shape=shape), mlir_mod_ctx() as ctx:
                ring_starts = Counter()

                class CountedDma(ProgramDma):
                    def queue_ring(self, ring, passes):
                        ring_starts[ring.lease.channel.column] += 1
                        self.assert_pass_bound(passes)
                        super().queue_ring(ring, passes)

                    @staticmethod
                    def assert_pass_bound(passes):
                        assert 0 < passes <= DMA_QUEUE_MAX_PASSES

                @device(AIEDevice.npu2)
                def array():
                    program = emit_program(place_program((dense_optimizer_engine(),)))
                    @runtime_sequence(*(np.ndarray[(n,), np.dtype[np.int32]] for n in extents))
                    def sequence(*args):
                        dma = CountedDma()
                        emit_fused(program,dma,*args,spec,lambda tasks: program.complete_stage(
                            'dense_adam',dma,args[4],marker['region_bytes']//4,element_bytes=4,upstream=tasks))

                ctx.module.operation.verify()
                if shape == (25088,4096,1,384):
                    # 16 invariant local rings per full column (three
                    # ingress/routing, three per core row, one output).
                    expected = {c: 16*((sum(w[c].count for w in spec.waves() if c < len(w)) + 255)//256)
                                for c in range(8)}
                    self.assertEqual(ring_starts, expected)

    def test_rejects_oversize_pack(self):
        with self.assertRaisesRegex(ValueError, '256 MiB'):
            DenseAdamFused(65536, 8192, 0, 128)
