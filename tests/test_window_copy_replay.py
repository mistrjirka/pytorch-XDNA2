"""Host-only address and resident-wave checks for window DMA copies."""
from collections import Counter, defaultdict
from itertools import product, zip_longest
import inspect
import unittest
from unittest.mock import patch

from _structural_dma_cost import emit


def addresses(offset, dimensions):
    for indices in product(*(range(size) for size, _ in dimensions)):
        yield offset + sum(i * stride for i, (_, stride) in zip(indices, dimensions, strict=True))


class WindowCopyReplay(unittest.TestCase):
    def test_wide_compact_pool_uses_single_block_with_worker_fence(self):
        result = emit('conv3x3w', 'g8_w66_c2_i128_v64_V2',
                      '--groups 8 --wp 66 --chunks 2 --in-cin 128 --pool 64 --pool-compact 2')
        self.assertFalse(result[3], result[3])
        self.assertEqual(result[0]['aiex.dma_await_task'], 8)

    def test_resnet_layer4_phase_resident_templates(self):
        from dma_program import ResidentDmaWave

        cost = Counter()
        banks = []
        launch = ResidentDmaWave.launch

        def capture(resident, specs, terminal, **kwargs):
            result = launch(resident, specs, terminal, **kwargs)
            remap = kwargs.get('remap')
            banks.append((resident, remap(2, 0) if remap else None, len(specs), len(terminal)))
            return result

        with patch.object(ResidentDmaWave, 'launch', capture):
            result = emit('conv3x3w', 'g32_w6_c2_i128_o1024_x4_R2',
                          '--groups 32 --wp 6 --chunks 2 --in-cin 128 --out-rs 1024 '
                          '--phase 4 --block-replay 2', resident_cost=cost,
                          selection=(('sum', 'phase'), ('prologue',)), mixed_window=True)
        self.assertFalse(result[3], result[3])
        self.assertEqual((cost['templates'], cost['refills'], cost['refill_syncs']), (2, 6, 48))
        self.assertEqual(len(banks), 8)
        first, second = banks[0][0], banks[1][0]
        self.assertIsNot(first, second)
        for block in range(2):
            address = (7, 1 << 28) if block else None
            self.assertEqual(banks[4*block:4*block+4],
                             [(first, address, 17, 8), (second, address, 16, 8)] * 2)

    def test_resnet_forward_stats_retains_feed_and_drain_templates(self):
        from dma_program import ResidentDmaWave

        cost = Counter()
        launches = []
        launch = ResidentDmaWave.launch

        def capture(resident, specs, terminal, **kwargs):
            remap = kwargs.get('remap')
            launches.append((resident, remap(2, 0) if remap else None,
                             len(specs), tuple(terminal)))
            return launch(resident, specs, terminal, **kwargs)

        with patch.object(ResidentDmaWave, 'launch', capture):
            result = emit('conv3x3w', 'g1_w4_c8_s2x128-2x128-2x128-2x128_p_b_R4',
                          '--groups 1 --wp 4 --chunks 8 --srcs 2:128,2:128,2:128,2:128 '
                          '--prologue 1 --stats 1 --block-replay 4', resident_cost=cost,
                          selection=(('conv', 'sum', 'combine', 'coef', 'copy'),
                                     ('prologue', 'stats')))
        self.assertFalse(result[3], result[3])
        self.assertEqual(cost['templates'], 2)
        self.assertEqual(cost['refills'], 6)
        self.assertEqual(cost['refill_syncs'], 48)
        # Eight terminal drains for each of the eight numerical waves;
        # the eight all-core completion shim drains are separate awaits.
        self.assertEqual(result[0]['aiex.npu.sync'], 64)
        self.assertEqual(result[0]['aiex.dma_await_task'], 8)
        feed, drain = (entry[0] for entry in launches[:2])
        self.assertIsNot(feed, drain)
        for block in range(4):
            address = (7, block * (1 << 28)) if block else None
            self.assertEqual(launches[2*block:2*block+2], [
                (feed, address, 18, tuple(range(10, 18))),
                (drain, address, 8, tuple(range(8))),
            ])

    def test_vgg_backward_epilogue_retains_feed_and_drain_templates(self):
        from dma_program import ResidentDmaWave

        cost = Counter()
        launches = []
        launch = ResidentDmaWave.launch

        def capture(resident, specs, terminal, **kwargs):
            remap = kwargs.get('remap')
            launches.append((resident, remap(2, 0) if remap else None))
            return launch(resident, specs, terminal, **kwargs)

        with patch.object(ResidentDmaWave, 'launch', capture):
            result = emit('conv3x3w', 'g1_w10_c8_s2x128-2x128-2x128-2x128_e128_R4',
                          '--groups 1 --wp 10 --chunks 8 --srcs 2:128,2:128,2:128,2:128 '
                          '--epilogue 128 --block-replay 4', resident_cost=cost,
                          selection=(('conv', 'fold_worker', 'sample_stream', 'combine'),
                                     ('prologue', 'epilogue')))
        self.assertFalse(result[3], result[3])
        self.assertEqual(cost['templates'], 2)
        self.assertEqual(cost['refills'], 6)
        feed, drain = (bank for bank, _ in launches[:2])
        self.assertIsNot(feed, drain)
        for block in range(1, 4):
            address = (7, block * (1 << 28))
            self.assertEqual(launches[2*block:2*block+2], [(feed, address), (drain, address)])

    def check_copy(self, groups, height, *, split=False, width=20, chunks=2):
        from conv3x3w import stream_key, stream_schedule
        from dma_program import ResidentDmaWave

        opts = {'groups': groups, 'wp': width, 'chunks': chunks,
                'split' if split else 'merge': height}
        if split:
            opts['in_cin'] = 64 * chunks
        key = stream_key(**opts)
        args = ' '.join(f'--{name.replace("_", "-")} {value}' for name, value in opts.items())
        schedule = stream_schedule(**opts, shared_transport=True)
        expected = {}
        for op in schedule.ops:
            if op.kind in ('fill', 'drain'):
                expected[op.fifo] = op.tap

        actual = defaultdict(list)
        launch = ResidentDmaWave.launch
        def capture(resident, specs, terminal, **kwargs):
            for tile, direction, _, frames, repeat, _ in specs:
                kind = 'M_IN' if str(direction).endswith('MM2S') else 'M_OUT'
                actual[kind, tile.col.value].extend(frames)
            return launch(resident, specs, terminal, **kwargs)

        cost = Counter()
        with patch.object(ResidentDmaWave, 'launch', capture):
            result = emit('conv3x3w', key, args, selection=(('copy',), ()), resident_cost=cost)
        self.assertFalse(result[3], (key, result[3]))
        self.assertEqual(set(actual), set(expected))
        for end, tap in expected.items():
            def emitted():
                for item in actual[end]:
                    yield from addresses(item.offset, item.dimensions)
            wanted = addresses(int(tap.offset), tuple(zip(tap.sizes, tap.strides)))
            self.assertTrue(all(a == b for a, b in zip_longest(emitted(), wanted)), end)
        return cost

    def check_block_replay(self, split, *, width=20, chunks=2, height=18, block_counts=(1, 2, 4), boundary=False):
        from aie.dialects import aiex
        from conv3x3w import stream_key, stream_schedule
        from dma_program import ResidentDmaWave

        base_opts = dict(groups=8, wp=width, chunks=chunks)
        if split:
            base_opts.update(in_cin=64 * chunks, split=height)
        else:
            base_opts.update(merge=height)
        schedule = stream_schedule(**base_opts, engines='copy', shared_transport=True)
        expected = {op.fifo: op.tap for op in schedule.ops if op.kind in ('fill', 'drain')}
        region = 1 << 28
        fixed = []
        for blocks in block_counts:
            opts = dict(base_opts)
            if blocks > 1:
                opts['block_replay'] = blocks
            key = stream_key(**opts)
            args = ' '.join(f'--{name.replace("_", "-")} {value}' for name, value in opts.items())
            actual = defaultdict(list)
            patches = []
            address_patch = aiex.npu_address_patch
            def record(*args, **kwargs):
                patches.append((kwargs['arg_idx'], kwargs['arg_plus']))
                return address_patch(*args, **kwargs)
            launch = ResidentDmaWave.launch
            def capture(resident, specs, terminal, **kwargs):
                if getattr(resident.dma, 'probe_fixed', False):
                    return launch(resident, specs, terminal, **kwargs)
                block = inspect.currentframe().f_back.f_locals['block']
                remap = kwargs.get('remap')
                for tile, direction, _, frames, _, _ in specs:
                    kind = 'M_IN' if str(direction).endswith('MM2S') else 'M_OUT'
                    for frame in frames:
                        port, byte = resident._patch(frame)
                        if remap:
                            port, byte = remap(port, byte)
                        actual[block, kind, tile.col.value].append((port, byte, frame.dimensions))
                return launch(resident, specs, terminal, **kwargs)
            cost = Counter()
            with self.subTest(blocks=blocks), patch.object(ResidentDmaWave, 'launch', capture), \
                 patch.object(aiex, 'npu_address_patch', record):
                result = emit('conv3x3w', key, args, selection=(('copy',), ()),
                              resident_cost=cost, encode_unlinked=True)
                self.assertFalse(result[3], (key, result[3]))
                if boundary:
                    self.assertGreater(cost['copy_boundary_reconfigs'], 0)
                    self.assertLessEqual(cost['copy_boundary_reconfigs'], blocks * 7 - 1)
                else:
                    self.assertEqual(cost['templates'], 1)
                self.assertIsNotNone(result[8], key)
                fixed.append(result[8])
                from check_structural_cost import check_window_refill_bytes
                issues = []
                check_window_refill_bytes(dict(key=key, arguments=args, resident_cost=cost,
                    instruction_bytes=result[5], fixed_instruction_bytes=result[8]), issues)
                self.assertFalse(issues, issues)
                for block in range(1, blocks):
                    for (kind, _), tap in expected.items():
                        physical = 0 if kind == 'M_IN' else 2
                        view = int(tap.offset) * 2 // region
                        port = 5 * (1 + view * 2 + block // 16) + physical
                        self.assertTrue(any(arg == port and byte // region == block % 16
                                            for arg, byte in patches), (block, kind, view))
                for block in range(blocks):
                    for (kind, column), tap in expected.items():
                        physical = 0 if kind == 'M_IN' else 2
                        base = int(tap.offset) * 2
                        if block:
                            view, within = divmod(base, region)
                            port = 5 * (1 + view * 2 + block // 16) + physical
                            base = (block % 16) * region + within
                        else:
                            port = physical
                        def wanted():
                            for offset in addresses(0, tuple(zip(tap.sizes, tap.strides))):
                                yield port, base + 2 * offset
                        def emitted():
                            for arg, offset, dimensions in actual[block, kind, column]:
                                for relative in addresses(0, dimensions):
                                    yield arg, offset + 2 * relative
                        self.assertTrue(all(a == b for a, b in zip_longest(emitted(), wanted())),
                                        (block, kind, column))
        if not boundary:
            self.assertEqual(len(set(fixed)), 1)

    def test_block_boundary_reconfiguration_keeps_logical_addresses(self):
        self.check_block_replay(False, width=8, chunks=1, height=2002, block_counts=(2, 4), boundary=True)

    def test_split_and_merge_block_replay_remap_every_element_in_order(self):
        for split in (False, True):
            with self.subTest(split=split):
                self.check_block_replay(split)

    def test_merge_and_split_preserve_each_endpoint_order(self):
        for split in (False, True):
            with self.subTest(split=split):
                cost = self.check_copy(8, 18, split=split)
                self.assertEqual(cost['templates'], 1)
                self.assertEqual(cost['waves'], 2)

    def test_wide_rows_reuse_available_ring_credits(self):
        cost = self.check_copy(1, 2, width=1028, chunks=8)
        self.assertEqual(cost['waves'], 1)
        self.assertEqual(cost['templates'], 1)
        # The previous emitter accepts these 1,025-frame rows; the second
        # starts with one live queue entry but no final partial-slot entry.
        cost = self.check_copy(2, 2, width=1642, chunks=5)
        self.assertEqual(cost['waves'], 2)
        self.assertEqual(cost['templates'], 1)
        # A 1,539-frame odd row needs a three-entry resident stripe plus
        # a resident remainder when the preceding pass is still half-used.
        cost = self.check_copy(2, 2, width=1028, chunks=12)
        self.assertEqual(cost['waves'], 4)
        self.assertEqual(cost['templates'], 2)

    def test_large_odd_height_preserves_boundary_order(self):
        cost = self.check_copy(2, 2002)
        self.assertLessEqual(cost['templates'], 3)
        self.assertGreater(cost['refills'], 0)

    def test_large_c64_boundary_residues_preserve_order(self):
        for width in (8, 12, 20):
            with self.subTest(width=width):
                cost = self.check_copy(4, 2002, width=width, chunks=1)
                self.assertLessEqual(cost['templates'], 2 + 4)
                self.assertLessEqual(cost['copy_boundary_reconfigs'], 3)
                from check_structural_cost import check_window_refill_bytes
                # Isolate the structural check from instruction encoding.
                variable = (48 * cost['patches'] + 24 * (cost['task_pushes'] + cost['ring_pushes'])
                            + 16 * cost['refill_syncs'])
                issues = []
                check_window_refill_bytes(dict(key='merge', arguments=f'--groups 4 --wp {width} '
                    '--chunks 1 --merge 2002', resident_cost=cost, fixed_instruction_bytes=0,
                    instruction_bytes=variable), issues)
                self.assertEqual(issues, [])

    def test_block_replay_tail_setup_is_fixed_within_parity(self):
        measurements = {}
        for blocks in (1, 2, 3, 4, 8):
            suffix = f'_R{blocks}' if blocks > 1 else ''
            flag = f' --block-replay {blocks}' if blocks > 1 else ''
            key = f'g2_w20_c2_y2002{suffix}'
            args = f'--groups 2 --wp 20 --chunks 2 --merge 2002{flag}'
            cost = Counter()
            result = emit('conv3x3w', key, args, selection=(('copy',), ()),
                          resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3], (key, result[3]))
            measurements[blocks] = (result[8], {k: v for k, v in cost.items() if k.startswith('fixed_bytes/')})
        self.assertEqual(measurements[1], measurements[3])
        self.assertEqual(measurements[2], measurements[4])
        self.assertEqual(measurements[2], measurements[8])
        odd, even = measurements[1][1], measurements[2][1]
        differences = {key: odd[key] - even[key] for key in odd if odd[key] != even[key]}
        # Four columns each have a standing tail BD on both memtile legs;
        # only those BD configurations and their queue-control setup differ.
        self.assertEqual(differences, {'fixed_bytes/bd_config': 8 * 48,
                                       'fixed_bytes/queue_control': 8 * 28})

    def test_merge_group_sweep_has_one_fixed_template(self):
        fixed = []
        for groups in (8, 16, 32, 64):
            cost = Counter()
            result = emit('conv3x3w', f'g{groups}_w20_c2_y18',
                          f'--groups {groups} --wp 20 --chunks 2 --merge 18',
                          selection=(('copy',), ()), resident_cost=cost, encode_unlinked=True)
            self.assertFalse(result[3])
            self.assertEqual(cost['templates'], 1)
            self.assertIsNotNone(result[8])
            fixed.append(result[8])
        self.assertEqual(len(set(fixed)), 1)


if __name__ == '__main__':
    unittest.main()
