"""Phase ingress replay preserves each endpoint's scheduled address order."""
from collections import Counter, defaultdict
from itertools import product, zip_longest
import unittest
from unittest.mock import patch

from _structural_dma_cost import emit
from check_structural_cost import check_window_refill_bytes


def addresses(offset, dimensions):
    for indices in product(*(range(size) for size, _ in dimensions)):
        yield offset + sum(i * stride for i, (_, stride) in zip(indices, dimensions, strict=True))


class PhaseResident(unittest.TestCase):
    def test_channel_sweep_and_exact_endpoint_order(self):
        from conv3x3w import stream_schedule
        from dma_program import ResidentDmaWave

        for chunks in (1, 2, 4, 8):
            groups = 2
            key = f'g{groups}_w20_c{chunks}_i{64*chunks}_x18'
            args = f'--groups {groups} --wp 20 --chunks {chunks} --in-cin {64*chunks} --phase 18'
            schedule = stream_schedule(groups=groups, wp=20, chunks=chunks, in_cin=64*chunks,
                                       phase=18, engines='phase', shared_transport=True)
            expected = defaultdict(list)
            for op in schedule.ops:
                if op.kind not in ('fill', 'drain'):
                    continue
                taps = op.chain.taps if op.chain else (op.tap,)
                expected[op.fifo].extend(taps)
            actual = defaultdict(list)
            launch = ResidentDmaWave.launch
            def capture(resident, specs, terminal, **kwargs):
                for tile, direction, channel, frames, _, _ in specs:
                    kind = 'C' if str(direction).endswith('S2MM') else 'B' if channel == 1 else 'A'
                    actual[kind, tile.col.value].extend(frames)
                return launch(resident, specs, terminal, **kwargs)
            cost = Counter()
            with self.subTest(chunks=chunks), patch.object(ResidentDmaWave, 'launch', capture):
                result = emit('conv3x3w', key, args, selection=(('phase',), ()), resident_cost=cost)
                self.assertFalse(result[3], (key, result[3]))
                self.assertEqual(cost['templates'], 2)
                self.assertEqual(set(actual), set(expected))
                for end, taps in expected.items():
                    def emitted():
                        for item in actual[end]:
                            yield from addresses(item.offset, item.dimensions)
                    def scheduled():
                        for tap in taps:
                            yield from addresses(int(tap.offset), tuple(zip(tap.sizes, tap.strides)))
                    self.assertTrue(all(a == b for a, b in zip_longest(emitted(), scheduled())), end)

    def test_direct_narrow_stats_has_only_initial_body_and_side_shapes(self):
        for width in (10, 98):
            for groups in (2, 10, 66):
                key = f'g{groups}_w{width}_c1_i64_p_n_b'
                args = (f'--groups {groups} --wp {width} --chunks 1 --in-cin 64 '
                        '--prologue 1 --narrow 1 --stats 1')
                cost = Counter()
                result = emit('conv3x3w', key, args, selection=(('conv',), ('prologue', 'stats')),
                              resident_cost=cost, encode_unlinked=True)
                self.assertFalse(result[3])
                issues = []
                stage = dict(key=key, arguments=args, resident_cost=cost,
                             instruction_bytes=result[5], fixed_instruction_bytes=result[8])
                check_window_refill_bytes(stage, issues)
                self.assertFalse(issues, (key, issues))
                bad = cost.copy()
                bad['templates'] = 4
                check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
                self.assertTrue(any('initial/body/side' in issue for issue in issues))

    def test_uniform_declared_groups_have_full_and_tail_banks(self):
        for groups in (4, 5):
            key = f'g{groups}_w34_c5_s2x128-2x128-1x64_t4-1-0-0-0_p'
            args = (f'--groups {groups} --wp 34 --chunks 5 --srcs 2:128,2:128,1:64 '
                    '--classes 4,1,0,0,0 --prologue 1')
            cost = Counter()
            selection = (('conv',), ('prologue',))
            result = emit('conv3x3w', key, args, selection=selection,
                          resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3])
            issues = []
            stage = dict(key=key, family='conv3x3w', arguments=args, selection=selection,
                         resident_cost=cost, instruction_bytes=result[5], fixed_instruction_bytes=result[8])
            check_window_refill_bytes(stage, issues)
            self.assertFalse(issues, issues)
            bad = cost.copy()
            bad['templates'] = 3
            check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
            self.assertTrue(any('uniform window groups' in issue for issue in issues))

    def test_stats_prelude_body_and_side_bound(self):
        for groups in (8, 16):
            key = f'g{groups}_w20_c4_s2x128-2x128_p_b'
            args = (f'--groups {groups} --wp 20 --chunks 4 --srcs 2:128,2:128 '
                    '--prologue 1 --stats 1')
            selection = (('conv',), ('prologue', 'stats'))
            cost = Counter()
            result = emit('conv3x3w', key, args, selection=selection,
                          resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3])
            issues = []
            stage = dict(key=key, family='conv3x3w', arguments=args, selection=selection,
                         resident_cost=cost, instruction_bytes=result[5], fixed_instruction_bytes=result[8])
            check_window_refill_bytes(stage, issues)
            self.assertFalse(issues, issues)
            bad = cost.copy()
            bad['templates'] = 4
            check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
            self.assertTrue(any('uniform window groups' in issue for issue in issues))

    def test_dw_first_body_tail_bound(self):
        for groups in (67, 120):
            key = f'dw_g{groups}_w130_c1_d1_p0_q0_xr64_dr64'
            args = (f'--groups {groups} --wp 130 --chunks 1 --cochunks 1 '
                    '--ci-pass 0 --co-pass 0 --x-rs 64 --d-rs 64')
            cost = Counter()
            result = emit('conv3x3w_dw', key, args, resident_cost=cost)
            self.assertFalse(result[3])
            issues = []
            variable = (48 * cost['patches'] + 24 * (cost['task_pushes'] + cost['ring_pushes'])
                        + 16 * cost['refill_syncs'])
            stage = dict(key=key, family='conv3x3w_dw', arguments=args, resident_cost=cost,
                         instruction_bytes=variable, fixed_instruction_bytes=0)
            check_window_refill_bytes(stage, issues)
            self.assertFalse(issues, issues)
            bad = cost.copy()
            bad['templates'] = 4
            check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
            self.assertTrue(any('dW exceeds' in issue for issue in issues))

    def test_uniform_epilogue_has_one_extra_side_geometry(self):
        for groups in (2, 8):
            key = f'g{groups}_w34_c4_s2x128-2x128_e128'
            args = (f'--groups {groups} --wp 34 --chunks 4 --srcs 2:128,2:128 '
                    '--epilogue 128')
            selection = (('conv',), ('epilogue',))
            cost = Counter()
            result = emit('conv3x3w', key, args, selection=selection,
                          resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3])
            issues = []
            stage = dict(key=key, family='conv3x3w', arguments=args, selection=selection,
                         resident_cost=cost, instruction_bytes=result[5], fixed_instruction_bytes=result[8])
            check_window_refill_bytes(stage, issues)
            self.assertFalse(issues, issues)
            bad = cost.copy()
            bad['templates'] = 4
            check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
            self.assertTrue(any('uniform window groups' in issue for issue in issues))

    def test_two_source_sum_full_and_tail_bound(self):
        for chunks in (1, 2):
            for groups in (3, 16):
                stride = chunks * 64
                key = f'g{groups}_w34_c{chunks}_s{chunks}x{stride}-{chunks}x{stride}_p_a2_l256'
                args = (f'--groups {groups} --wp 34 --chunks {chunks} '
                        f'--srcs {chunks}:{stride},{chunks}:{stride} --prologue 1 --add 2 --combine 256')
                cost = Counter()
                result = emit('conv3x3w', key, args, selection=(('combine',), ('prologue',)),
                              resident_cost=cost, encode_unlinked=True)
                self.assertFalse(result[3])
                issues = []
                stage = dict(key=key, arguments=args, resident_cost=cost,
                             instruction_bytes=result[5], fixed_instruction_bytes=result[8])
                check_window_refill_bytes(stage, issues)
                self.assertFalse(issues, (key, issues))
                bad = cost.copy()
                bad['templates'] = 3
                check_window_refill_bytes(dict(stage, resident_cost=bad), issues)
                self.assertTrue(any('full/tail' in issue for issue in issues))

    def test_phase_patch_count_is_bounded_by_resident_shim_bds(self):
        for groups in (1, 2, 4, 8, 16):
            key = f'g{groups}_w20_c2_i128_x18'
            args = f'--groups {groups} --wp 20 --chunks 2 --in-cin 128 --phase 18'
            cost = Counter()
            result = emit('conv3x3w', key, args, selection=(('phase',), ()),
                          resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3])
            issues = []
            check_window_refill_bytes(dict(key=key, arguments=args, resident_cost=cost,
                                           instruction_bytes=result[5], fixed_instruction_bytes=result[8]), issues)
            self.assertEqual(issues, [])


if __name__ == '__main__':
    unittest.main()
