"""Compile the former per-op window routes into unlinked host instruction streams."""
from collections import Counter
import unittest
import shlex
from unittest.mock import patch

from _structural_dma_cost import emit


class StagedWindowIngress(unittest.TestCase):
    def test_c4096_replay_keeps_block_16_distinct_from_zero(self):
        from dma_program import ProgramDma

        replay = ProgramDma.replay_shim_chain
        aliases = []
        def record(dma, task, patches, **kw):
            aliases.extend(p for p in patches if p is not None and p[0] >= 5)
            return replay(dma, task, patches, **kw)

        cost = Counter()
        with patch.object(ProgramDma, 'replay_shim_chain', record):
            result = emit('conv3x3w', 'g3_w34_c1_i64_p_R32',
                          '--groups 3 --wp 34 --chunks 1 --in-cin 64 --prologue 1 --block-replay 32',
                          encode_unlinked=True, resident_cost=cost)
        self.assertFalse(result[3])
        self.assertEqual(cost['templates'], 1)
        self.assertEqual(cost['refills'], 31)
        # Every block-varying port is banked (X: 5/10, B: 6/11, C: 7/12);
        # the B bank keeps its exact mapping, so block 16 stays distinct
        # from block 0 on every port. Each replayed wave moves identical
        # bytes to identical addresses as the per-block stream it replaces:
        # one template, uniform per-block waves, only the bank changes.
        by_port = {}
        for port, offset in aliases:
            by_port.setdefault(port, []).append(offset)
        self.assertEqual(sorted(by_port), [5, 6, 7, 10, 11, 12])
        region = 1 << 28
        b_bank = [(6 if b < 16 else 11, (b % 16) * region) for b in range(1, 32)]
        self.assertEqual([(6, o) for o in by_port[6]] + [(11, o) for o in by_port[11]], b_bank)
        for port, bank in ((5, 0), (10, 1), (7, 0), (12, 1)):
            # Uniform waves: every block contributes the same frame count,
            # each frame advanced by whole regions (within offset intact).
            blocks_in_bank = 15 if bank == 0 else 16
            self.assertEqual(len(by_port[port]) % blocks_in_bank, 0)
            frames_per_block = len(by_port[port]) // blocks_in_bank
            self.assertGreater(frames_per_block, 0)
            for offset in by_port[port]:
                block, within = divmod(offset, region)
                self.assertLess(block, 16)
                self.assertLess(within, region)

    def test_epilogue_steady_setup_is_fixed_across_groups(self):
        from conv3x3w import stream_key

        for chunks in (2, 5, 10, 18):
            sources = ','.join(['2:128'] * (chunks // 2) + (['1:64'] if chunks % 2 else []))
            classes = f'{chunks - chunks // 5},{chunks // 5},0,0,0'
            measurements = []
            for groups in (1, 2, 4, 8):
                key = stream_key(groups, 4, chunks, srcs=sources, classes=classes,
                                 epilogue=128, epi_dot=128)
                args = (f'--groups {groups} --wp 4 --chunks {chunks} --srcs {sources} '
                        f'--classes {classes} --epilogue 128 --epi-dot 128')
                result = emit('conv3x3w', key, args, encode_unlinked=True,
                              resident_cost=Counter())
                self.assertFalse(result[3], (key, result[3]))
                self.assertIsNotNone(result[5], key)
                self.assertIsNotNone(result[8], key)
                measurements.append((result[5], result[8]))
            with self.subTest(chunks=chunks):
                # One group has a different standing full/tail ring mix;
                # subsequent groups reuse the same steady-state descriptor banks.
                self.assertLessEqual(measurements[0][0], measurements[1][0])
                self.assertEqual(len({fixed for _, fixed in measurements[1:]}), 1)

    def test_sigmoid_backward_grows_only_by_counted_ring_pushes(self):
        from conv3x3w import stream_key

        tail = ('--wp 130 --chunks 1 --srcs 1:128 --classes 0,1,0,0,0 '
                '--prologue 2 --narrow 1 --exports 1 --sigmoid-backward 1 --saved 64')
        opts = dict(srcs='1:128', classes='0,1,0,0,0', prologue=2, narrow=1,
                    exports=1, sigmoid_backward=1, saved=64)
        measurements = []
        for groups in (32, 128):
            cost = Counter()
            counts, _, _, issues, _, encoded, _, _, _ = emit(
                'conv3x3w', stream_key(groups, 130, 1, **opts), f'--groups {groups} {tail}',
                encode_unlinked=True, selection=(('conv',), ('prologue', 'sigmoid_backward')),
                resident_cost=cost)
            self.assertFalse(issues)
            self.assertEqual(cost['templates'], 1)
            self.assertEqual(cost['refills'], 0)
            measurements.append((counts, encoded))
        (small, small_bytes), (large, large_bytes) = measurements
        for op in ('aie.dma_bd', 'aiex.dma_configure_task', 'aiex.dma_start_task', 'aiex.npu.address_patch'):
            self.assertEqual(small[op], large[op], op)
        self.assertEqual(large_bytes - small_bytes,
                         (large['aiex.npu.write32'] - small['aiex.npu.write32']) * 24)

    def test_compact_sigmoid_drains_only_four_lanes_per_pixel(self):
        import conv3x3w as cw

        opts = dict(wp=130, chunks=1, srcs='1:128', classes='0,1,0,0,0', prologue=2,
                    narrow=1, exports=1, sigmoid_backward=1, saved=64, engines='conv',
                    program='prologue+sigmoid_backward', shared_transport=True)
        for groups in (32, 128):
            plans = [cw.stream_schedule(groups=groups, out_rs=width, **opts) for width in (0, 4)]
            for plan, width in zip(plans, (64, 4), strict=True):
                drains = [op.tap for op in plan.ops if op.kind == 'drain' and op.fifo[0] == 'C']
                self.assertEqual(len(drains), groups//2 * cw.COLS)
                self.assertTrue(all(tuple(tap.sizes) == (cw.ROWS, 2, cw.M_CORE, width) for tap in drains))
                self.assertEqual(dict(plan.params[0])[cw.RTP_PCH], int(width == 4))
        with self.assertRaisesRegex(ValueError, 'compact sigmoid'):
            cw.stream_schedule(groups=32, out_rs=4, **dict(opts, prologue=0))

    def test_split_ingress_replays_resident_bank(self):
        # Pin the former zoo routes independently of subsequent captures.
        cases = (
            ('g38_w98_c2_s1x64-1x128_t0-2-0-0-0_p2_n_e64',
             '--groups 38 --wp 98 --chunks 2 --srcs 1:64,1:128 --classes 0,2,0,0,0 --prologue 2 --narrow 1 --epilogue 64',
             ('prologue', 'epilogue'), 34),
            ('g38_w98_c3_s1x64-1x64-1x64_t2-1-0-0-0_p_n_b',
             '--groups 38 --wp 98 --chunks 3 --srcs 1:64,1:64,1:64 --classes 2,1,0,0,0 --prologue 1 --narrow 1 --stats 1',
             ('prologue', 'stats'), 35),
            ('g1_w4_c10_s2x128-2x128-2x128-2x128-2x128_t8-2-0-0-0_e128_d128',
             '--groups 1 --wp 4 --chunks 10 --srcs 2:128,2:128,2:128,2:128,2:128 --classes 8,2,0,0,0 --epilogue 128 --epi-dot 128',
             ('epilogue',), 50),
            ('g2_w4_c10_s2x128-2x128-2x128-2x128-2x128_t8-2-0-0-0_e128_d128',
             '--groups 2 --wp 4 --chunks 10 --srcs 2:128,2:128,2:128,2:128,2:128 --classes 8,2,0,0,0 --epilogue 128 --epi-dot 128',
             ('epilogue',), 50),
        )
        for key, args, fragments, limit in cases:
            with self.subTest(key=key):
                cost = Counter()
                result = emit('conv3x3w', key, args, encode_unlinked=True,
                              selection=(('conv',), fragments), resident_cost=cost)
                self.assertFalse(result[3])
                self.assertGreater(cost['waves'], 0)
                if not key.startswith('g1_'):
                    self.assertGreater(cost['refills'], 0)
                self.assertLessEqual(cost['templates'], limit)
                from check_structural_cost import _staged_window_bound
                words = shlex.split(args)
                expected, capacity = _staged_window_bound(dict(zip(words[::2], words[1::2])),
                                                          (('conv',), fragments))
                self.assertEqual(cost['templates'], expected)
                self.assertLessEqual(expected, capacity)
                from check_structural_cost import check_window_refill_bytes
                bad = cost.copy()
                bad['templates'] += 1
                issues = []
                check_window_refill_bytes(dict(key=key, family='conv3x3w', arguments=args,
                    selection=(('conv',), fragments), resident_cost=bad,
                    instruction_bytes=result[5], fixed_instruction_bytes=result[8]), issues)
                self.assertTrue(any('route count' in issue for issue in issues), issues)


if __name__ == '__main__':
    unittest.main()
