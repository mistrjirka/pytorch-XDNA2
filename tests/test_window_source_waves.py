"""Host checks of source order and output addresses for window waves."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))


class WindowWaves(unittest.TestCase):
    def test_split_wide_stats_geometry_finishes_before_first_taps(self):
        from conv3x3w import stream_schedule

        schedule = stream_schedule(groups=38, wp=98, chunks=3,
            srcs='1:64,1:64,1:64', classes='2,1,0,0,0', prologue=1,
            narrow=1, stats=1, engines='conv', program='prologue+stats', shared_transport=True)
        # The shared emitter dequeues groups at finish, not at fill. The
        # controls at the end of B must reach the core before any taps.
        fills = [op for op in schedule.ops if op.kind == 'fill' and op.fifo == ('B',0)]
        self.assertEqual(fills[0].tap.offset, max(op.tap.offset for op in fills))
        self.assertGreater(fills[0].tap.offset, 0)
        order = {op.group: i for i, op in enumerate(schedule.ops) if op.kind == 'finish'}
        self.assertLess(order[fills[0].group], min(order[op.group] for op in fills[1:]))

    def test_plain_and_block_replay_rtp_do_not_overwrite_dispatch_selector(self):
        from conv3x3w import RTP_BLOCK_GROUPS, stream_schedule
        from engine_catalogue import ProgramSelection
        from shared_engines import window_engine
        from shared_program import place_program

        engine = window_engine(ProgramSelection(('conv',), ()))
        placement = place_program((engine,), stack_bytes=640)
        for blocks in (0, 3):
            schedule = stream_schedule(groups=2, wp=18, chunks=2, in_cin=128,
                                       block_replay=blocks, shared_transport=True)
            for params in schedule.params:
                fields = dict(params)
                self.assertEqual(fields[RTP_BLOCK_GROUPS], 2 if blocks else 0)
                self.assertLess(max(fields), placement.selector)

    def test_transform_replay_keeps_tap_groups_zero_in_a_mixed_image(self):
        from conv3x3w import RTP_BLOCK_GROUPS, RTP_MAT, stream_schedule

        # The second stream in the VGG forward command uses the same image
        # as a tap convolution. Its worker must execute two transform blocks
        # of six tiles, with no tap iterations at all.
        schedule = stream_schedule(groups=3, wp=34, chunks=2, srcs='2:128,2:128',
                                   prologue=1, add=2, combine=256, block_replay=2,
                                   engines='conv+combine+copy', program='prologue',
                                   shared_transport=True)
        for params in schedule.params:
            fields = dict(params)
            self.assertEqual(fields[0], 0)
            self.assertEqual(fields[RTP_BLOCK_GROUPS], -2)
            self.assertEqual(fields[RTP_MAT], 6)

    def test_narrow_tap_replay_uses_worker_iterations_not_grid_groups(self):
        from conv3x3w import RTP_BLOCK_GROUPS, stream_schedule

        schedule = stream_schedule(groups=6, wp=34, chunks=2, in_cin=128,
                                   narrow=1, block_replay=2, shared_transport=True)
        for params in schedule.params:
            fields = dict(params)
            self.assertEqual(fields[0], 6)
            self.assertEqual(fields[RTP_BLOCK_GROUPS], 3)

    def test_source_major_sum_preserves_source_and_destination_order(self):
        from conv3x3w import RTP_BDROP, stream_schedule

        options = dict(groups=69, wp=66, chunks=1, add=2, srcs='1:64,1:64', out_rs=128)
        old = stream_schedule(**options)
        new = stream_schedule(**options, engines='sum', program='none', shared_transport=True)
        self.assertTrue(new.sum_second_ingress)
        self.assertFalse(any(op.fifo == ('B', 0) for op in new.ops))
        self.assertEqual(dict(new.params[0])[RTP_BDROP], 0)
        for col in range(8):
            before = [tuple(int(t.offset) for t in op.chain.taps) for op in old.ops
                      if op.kind == 'fill' and op.fifo == ('A', col)]
            after = [op for op in new.ops if op.kind == 'fill' and op.fifo in (('A', col), ('A1', col))]
            got = []
            for a, b in zip(after[::2], after[1::2], strict=True):
                self.assertEqual((a.fifo, b.fifo), (('A', col), ('A1', col)))
                first, second = a.tap, b.tap
                self.assertEqual(first.sizes, second.sizes)
                for k in range(first.sizes[0]):
                    got.append(tuple(int(t.offset) + k * t.strides[0] for t in (first, second)))
            self.assertEqual(got, before)

            def rows(tap):
                n, i, j, _ = tap.sizes
                s0, s1, s2, _ = tap.strides
                return [tap.offset + a*s0 + b*s1 + c*s2
                        for a in range(n) for b in range(i) for c in range(j)]

            # Old C uses [core, half, row]; new C uses [group, 1, row].
            # Flatten the old core/half pair before comparing row addresses.
            old_rows = []
            for op in old.ops:
                if op.kind == 'drain' and op.fifo == ('C', col):
                    tap = op.tap
                    n, i, j, _ = tap.sizes
                    s0, s1, s2, _ = tap.strides
                    old_rows.extend(tap.offset + a*s0 + b*s1 + c*s2
                                    for a in range(n) for b in range(i) for c in range(j))
            self.assertEqual([offset for op in new.ops if op.kind == 'drain' and op.fifo == ('C', col)
                              for offset in rows(op.tap)], old_rows)

    def test_sum_falls_back_when_iteration_stride_exceeds_word_field(self):
        from conv3x3w import stream_schedule

        s = stream_schedule(groups=3, wp=66, chunks=1, add=2, srcs='1:512,1:64',
                            out_rs=128, engines='sum', program='none', shared_transport=True)
        self.assertFalse(s.sum_second_ingress)

    def test_real_b_excludes_second_ingress(self):
        from conv3x3w import stream_schedule
        s = stream_schedule(groups=3, wp=66, chunks=1, add=2, srcs='1:64,1:64',
                            out_rs=128, engines='sum', program='prologue', prologue=3,
                            shared_transport=True)
        self.assertFalse(s.sum_second_ingress)
        self.assertTrue(any(op.fifo == ('B', 0) for op in s.ops))

    def test_epilogue_preloads_b_and_preserves_xe_addresses(self):
        from conv3x3w import stream_schedule
        options = dict(groups=65, wp=66, chunks=1, in_cin=64, epilogue=64,
                       engines='conv', program='epilogue')
        legacy = stream_schedule(**options)
        wave = stream_schedule(**options, shared_transport=True)
        self.assertEqual(wave.epi_resident_objects, 10)
        loads = [op for op in wave.ops if op.kind == 'fill']
        self.assertEqual(loads[0].fifo, ('BPRE', 0))
        self.assertEqual(sum(op.fifo[0] == 'BPRE' for op in loads), 1)
        self.assertFalse(any(op.fifo[0] in ('A1', 'B') for op in loads))

        # The Xe packet is stored [row][half][lane]; memory egress sends
        # [half][row][lane] before the unchanged core's input transpose.
        for col in range(8):
            previous = [op.tap for op in legacy.ops if op.fifo == ('A', col) and op._rt_data == 'xe']
            gathered = [op.tap for op in loads if op.fifo == ('XE', col)]
            it = iter(previous)
            for tap in gathered:
                groups, cores, rows, lanes = tap.sizes
                gs, cs, rs, _ = tap.strides
                self.assertEqual(lanes, 128)
                for group in range(groups):
                    old = next(it)
                    self.assertEqual(tuple(old.sizes), (cores, 2, rows, 64))
                    self.assertEqual(tuple(old.strides), (cs, 64, rs, 1))
                    self.assertEqual(old.offset, tap.offset + group * gs)
            self.assertIsNone(next(it, None))

    def test_compact_pool_covers_every_pixel_without_crossing_samples(self):
        from conv3x3w import stream_schedule, WIN_ROWS
        from window_pool_raster import PoolRaster
        for height, pitch in ((60, 66), (64, 66), (96, 98), (128, 34)):
            p = PoolRaster(16, height, pitch, WIN_ROWS, 64)
            self.assertTrue(p.admits())
            seen = set()
            for band in range(p.bands):
                for col in range(8):
                    first, start, size, offsets = p.band(band, col)
                    self.assertLessEqual(start + size, p.input_sample)
                    self.assertLessEqual(size, 4 * WIN_ROWS)
                    for row, off in enumerate(offsets):
                        y = first + row
                        seen.add(y)
                        if 0 < y < p.half_rows-1:
                            x0 = (2*y-1)*pitch + 1 - start - off
                            x1 = x0 + 2*(p.half_pitch-3) + pitch + 1
                            self.assertGreaterEqual(x0, 0)
                            self.assertLess(x1, WIN_ROWS)
            self.assertEqual(seen, set(range(p.half_rows)))
        s = stream_schedule(groups=64, wp=66, chunks=1, pool=64, in_cin=64,
                            engines='pool', program='none', shared_transport=1, pool_compact=2)
        self.assertEqual(s.C_ty.__args__[0], (128 * (64*34*34 + 4096),))
        self.assertEqual(sum(op.fifo == ('PC', 0) for op in s.ops), 1)

    def test_epilogue_k2_and_narrow_preload_and_keep_legacy_addresses(self):
        from conv3x3w import stream_schedule, WIN_ROWS, M_CORE
        for chunks, narrow in ((2, False), (1, True)):
            c = chunks*64
            opts = dict(groups=132, wp=66, chunks=chunks, in_cin=c, epilogue=c,
                        narrow=narrow, engines='conv', program='epilogue')
            legacy = stream_schedule(**opts)
            wave = stream_schedule(**opts, shared_transport=1)
            self.assertEqual(wave.epi_resident_objects, 19 if chunks == 2 else 10)
            loads = [op for op in wave.ops if op.kind == 'fill']
            self.assertEqual(loads[0].fifo, ('BPRE', 0))
            self.assertEqual(sum(op.fifo[0] == 'BPRE' for op in loads), 1)
            for col in range(8):
                old = [(op.tap.offset, tuple(op.tap.strides)) for op in legacy.ops
                       if op.fifo == ('A', col) and op._rt_data == 'x']
                got = []
                for op in loads:
                    if op.fifo != ('A', col):
                        continue
                    self.assertEqual(op.tap.sizes[-2], WIN_ROWS + 3*M_CORE)
                    for g in range(op.tap.sizes[0]):
                        base = op.tap.offset + g*op.tap.strides[0]
                        got.append(base)
                        if narrow:
                            got.append(base + op.tap.strides[1])
                self.assertEqual(got, [base for base, _ in old])

    def test_wide_narrow_slab_preserves_both_sources_and_segments(self):
        from conv3x3w import stream_schedule, M_CORE, SEG_ROWS
        opts = dict(groups=68, wp=130, chunks=2, narrow=1, srcs='1:64,1:64',
                    classes='1,1,0,0,0', prologue=1, engines='conv', program='prologue')
        legacy = stream_schedule(**opts)
        packed = stream_schedule(**opts, shared_transport=1)
        self.assertTrue(packed.wide_pair)
        for col in range(8):
            original = [int(t.offset) for op in legacy.ops if op.fifo == ('A',col) for t in op.chain.taps]
            actual = []
            for op in packed.ops:
                if op.fifo != ('PA',col):
                    continue
                length, offsets = packed.pool_slabs[op.group,col]
                self.assertEqual(length,3*M_CORE+2*130+SEG_ROWS)
                self.assertLessEqual(length*64*2,101376)
                for g in range(op.tap.sizes[0]):
                    for tap in op.chain.taps:
                        self.assertEqual(tuple(tap.strides[1:]),(0,64,1))
                        actual.extend(int(tap.offset)+g*tap.strides[0]+off*64 for off in offsets)
            self.assertEqual(actual,original)

    def test_k3_pairs_invariant_b_with_affine_xe(self):
        from conv3x3w import stream_schedule
        schedule = stream_schedule(groups=137, wp=66, chunks=3, in_cin=192, epilogue=64,
                                   engines='conv', program='epilogue', shared_transport=1)
        self.assertEqual(schedule.epi_resident_objects, 28)
        self.assertFalse(any(op.fifo == ('BPRE', 0) for op in schedule.ops))
        pairs = [op.chain.parts for op in schedule.ops if op.fifo == ('XE', 0)]
        self.assertEqual([parts[1][1].sizes[0] for parts in pairs], [64, 64, 9])
        for (b, bt), (xe, et) in pairs:
            self.assertEqual((b, xe, bt.offset, bt.strides[0]), ('b', 'xe', 0, 0))
            self.assertEqual(bt.sizes[0], et.sizes[0])
            self.assertEqual(bt.sizes[-1], 28 * 1024)
            self.assertEqual(et.strides[0], 2048 * 64)

    def test_standalone_window_memtile_cost(self):
        from stage_storage import plan_stage_storage
        from window_stage import window_storage
        for sum_ingress, epi_ingress, expected in ((False, False, 185344), (True, False, 286720),
                                                    (False, True, 480256), (True, True, 480256)):
            _, memory, _ = window_storage(sum_ingress=sum_ingress, epi_ingress=epi_ingress)
            placement = plan_stage_storage((memory,), persistent_bytes=0, capacity_bytes=524288)
            self.assertEqual(placement.required_bytes, expected)

    def test_pool_select_replay_keeps_epilogue_wave_bytes(self):
        # Pool-select/BPRE must not re-read X/B per block: the replayed
        # template is op-identical to the per-block template (epilogue wave
        # with one BPRE preload), so each block moves one block's bytes.
        # Plain waves would read 3x X and 2x B without the preload.
        from conv3x3w import stream_schedule
        options = dict(groups=2, wp=18, chunks=2, in_cin=128, prologue=2, epilogue=256,
                       classes='0,2,0,0,0', engines='conv', program='prologue+epilogue',
                       shared_transport=True)
        kinds = ('fill', 'drain')
        def signature(schedule):
            out = []
            for op in schedule.ops:
                if op.tap is None:
                    out.append((op.kind, op.fifo))
                else:
                    out.append((op.kind, op.fifo, tuple(op.tap.sizes), tuple(op.tap.strides), int(op.tap.offset)))
            return out
        def traffic(schedule):
            counts = {}
            for op in schedule.ops:
                if op.tap is None or op.kind != 'fill':
                    continue
                n = 1
                for size in op.tap.sizes:
                    n *= size
                counts[op.fifo] = counts.get(op.fifo, 0) + n * 2
            return counts
        per_block = stream_schedule(**options, block_replay=0)
        replayed = stream_schedule(**options, block_replay=2)
        self.assertEqual(signature(replayed), signature(per_block))
        plain = traffic(per_block)
        self.assertEqual(plain[('BPRE', 0)], 10240)
        self.assertFalse(any(fifo == ('B', 0) for fifo in plain))
        self.assertEqual(sum(v for (k, _), v in plain.items() if k == 'A'), 8 * 199680)
        self.assertEqual(traffic(replayed), plain)

    def test_only_sum_storage_grows(self):
        from shared_engines import window_engine
        from engine_catalogue import select_window_program
        from window_stage import window_storage
        plain = window_engine(select_window_program('conv', 'none'))
        summed = window_engine(select_window_program('sum', 'none'))
        baseline = window_storage(sum_elements=4)[1]
        self.assertEqual(plain.memory, baseline)
        self.assertEqual(summed.memory.frames[:-1], baseline.frames)
        self.assertEqual(summed.memory.frames[-1].name, 'sum_in')


if __name__ == '__main__':
    unittest.main()
