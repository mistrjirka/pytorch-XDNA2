"""Producer drain recipes visit every real G value once and never P/M/V."""
import ast
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from dw_flat_output import FlatOutput, MAP_GROUP, MAP_STEP, MapOutput, MapSchedule
from raw_flat_copy import RawFlatCopy


class FlatDwOutputTest(unittest.TestCase):
    def test_short_map_reads_live_frames_without_changing_chunk_offsets(self):
        out=MapOutput(25088,4096,False,384)
        full=MapSchedule(MAP_GROUP,out).input_run(4,6,3,6)
        for rows,steps in ((8,1),(17,2),(999,63),(1024,64),(1025,64)):
            depth=1 if steps<64 else 2
            schedule=MapSchedule(rows,out)
            xs,dy=schedule.input_run(4,6,1,6)
            self.assertEqual(schedule.steps_per_group,steps)
            self.assertEqual((xs[1],dy[1]),(steps*MAP_STEP*64,steps*MAP_STEP*128))
            self.assertEqual(xs[2][-2],(steps,MAP_STEP*64))
            self.assertEqual(dy[2][-3],(steps,MAP_STEP*64))
            self.assertEqual(steps%depth,0)
            if schedule.iterated:
                self.assertEqual(xs[0],full[0][0])
                self.assertEqual(dy[0],full[1][0])

    def test_map_shim_counted_strides_are_word_aligned_even_for_singletons(self):
        for interleaved in (False, True):
            output = MapOutput(25088, 192, interleaved)
            schedule = MapSchedule(2, output)
            for co, ci, repeats in schedule.waves(bias=True):
                for column in range(6):
                    count = schedule.column_passes(ci, repeats, column)
                    if not count:
                        continue
                    x, dy = schedule.inputs(co, ci, column, count)
                    start, g = output.drain(co, ci, column, count)
                    for dims in (x[2], dy[2], g):
                        self.assertEqual(len(dims), 4)
                        self.assertTrue(all(stride % 2 == 0 for _, stride in dims[1:-1]))
                    self.assertEqual(start % output.chunk_stride, 1024 if interleaved else 0)
                    self.assertEqual(g[0], (count, 48 * output.chunk_stride))
                    self.assertLess(start + sum((n-1)*s for n,s in g), output.values)

    def test_four_port_map_tail_preserves_x_and_g_addresses(self):
        output = MapOutput(2176, 259, True, 896)
        schedule = MapSchedule(7, output)
        for co in range(output.co_blocks):
            for port in range(4):
                first = 6 + port
                xs, dy = schedule.input_run(co, first, 7, 4)
                gs, gd = output.drain_run(co, first, 7, 4)
                self.assertEqual(dy[2][0], (7, 0))
                for n in range(7):
                    chunk = first + 4*n
                    x_ref, dy_ref = schedule.inputs(co, chunk//6, chunk%6, 1)
                    g_ref, _ = output.drain(co, chunk//6, chunk%6, 1)
                    self.assertEqual(xs[0] + n*xs[2][0][1], x_ref[0])
                    self.assertEqual(dy[0], dy_ref[0])
                    self.assertEqual(gs + n*gd[0][1], g_ref)

    def test_blocked_source_to_interleaved_g(self):
        # Includes partial ci/co blocks, the G1024 boundary, multiple passes,
        # and byte-short frames. No hardware or backend import is needed.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'xdna_train/_designs/conv3x3w_dw.py').read_text())
        columns = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(name, ast.Name) and name.id == 'S2_COLS' for name in node.targets))
        cases = [(3,64,3,0), (65,35,3,0), (195,129,3,0), (64,4,3,0), (128,128,3,0),
                 (3,4,1,0), (195,4,1,0), (64,128,3,1), (128,65,3,1)]
        cases = [(*case, 0) for case in cases] + [(3,4,4,0,3), (32,64,4,0,32), (65,17,4,0,65),
                                                   (32,65,4,0,64), (65,129,4,0,128)]
        cases = [(*case, 0, 0) for case in cases] + [(3,65,9,0,0,1,4), (3,17,7,0,0,2,3), (1,5,5,0,0,1,0)]
        for cin, cout, kernel, s2, phase_stride, stem_stride, stem_padding, raw in [
                (*case, raw) for case in cases for raw in (False, True)]:
            with self.subTest(cin=cin, cout=cout, kernel=kernel, s2=s2, phase_stride=phase_stride,
                              stem_stride=stem_stride, stem_padding=stem_padding, raw=raw):
                spec = FlatOutput(cin, cout, kernel, phase_stride, stem_stride, stem_padding)
                inverse = {}
                if stem_stride:
                    origin = (-stem_padding) // stem_stride
                    groups = ((kernel - 1 - stem_padding) // stem_stride - origin) // 3 + 1
                    for ci, ky, kx in itertools.product(range(cin), range(kernel), range(kernel)):
                        y, a = divmod(ky - stem_padding, stem_stride)
                        x, b = divmod(kx - stem_padding, stem_stride)
                        gy, ty = divmod(y - origin, 3)
                        gx, tx = divmod(x - origin, 3)
                        source_ci = (((gy * groups + gx) * stem_stride + a) * stem_stride + b) * cin + ci
                        self.assertNotIn((source_ci, ty, tx), inverse)
                        inverse[source_ci, ty, tx] = ci, ky, kx
                chunks, cochunks = (spec.effective_channels(s2) + 63) // 64, (cout + 63) // 64
                seen = set()
                for ci_pass in range(chunks // 4 if s2 else (chunks + 1) // 2):
                    for co_pass in range((cochunks + 1) // 2):
                        drains = (RawFlatCopy(cin,cout,kernel,ci_pass,co_pass,s2,phase_stride,stem_stride,stem_padding).drains(s2_columns=columns) if raw else
                                  spec.drains(chunks=chunks, cochunks=cochunks, ci_pass=ci_pass, co_pass=co_pass,
                                              chunk=1024, object_words=2560, s2=s2, s2_columns=columns))
                        for drain in drains:
                            self.assertLessEqual(len(drain.sinks) + int(raw), 16)
                            if raw:
                                self.assertLessEqual(drain.dimensions[0][0], 4)
                            co, blocks, lanes, scalar = drain.dimensions
                            self.assertEqual(scalar, (4, 1))
                            self.assertEqual(drain.length, blocks[0] * lanes[0] * 4)
                            sources = []
                            for e, b, a in itertools.product(range(co[0]), range(blocks[0]), range(lanes[0])):
                                byte = drain.offset + e * co[1] + b * blocks[1] + a * lanes[1]
                                self.assertEqual(byte % 4, 0)
                                self.assertLessEqual(byte + 4, 4 * 6144 * 4)
                                # Independent inverse of the documented raw
                                # [row,dx,cib,cob,ci-lane,co-lane] source ABI.
                                row, remaining = divmod(byte // 4, 6144)
                                dx, remaining = divmod(remaining, 2048)
                                cib, remaining = divmod(remaining, 256)
                                cob, remaining = divmod(remaining, 64)
                                a_lane, e_lane = divmod(remaining, 8)
                                ci = (ci_pass if s2 else 2 * ci_pass + drain.column // 3) * 64 + cib * 8 + a_lane
                                phase, dy = columns[drain.column] if s2 else (0, drain.column % 3)
                                if stem_stride:
                                    self.assertIn((ci,dy,dx), inverse)
                                    ci, ky, kx = inverse[ci,dy,dx]
                                else:
                                    if kernel == 4:
                                        phase, ci = divmod(ci, phase_stride)
                                    ky, kx = ((2 * dy - 1 + phase // 2, 2 * dx - 1 + phase % 2)
                                              if s2 or kernel == 4 else (dy, dx))
                                co_index = co_pass * 128 + row * 32 + cob * 8 + e_lane
                                self.assertLess(ci, cin)
                                self.assertLess(co_index, cout)
                                limit = kernel if stem_stride or kernel == 4 else 3
                                self.assertTrue(0 <= ky < limit and 0 <= kx < limit)
                                if kernel == 1:
                                    self.assertEqual((ky, kx), (1, 1))
                                tap = ky * kernel + kx if kernel != 1 else 0
                                sources.append((co_index * cin + ci) * kernel ** 2 + tap)
                            targets = []
                            for sink in drain.sinks:
                                for at in range(sink.values):
                                    physical = sink.offset + at * sink.stride
                                    self.assertLess(physical, spec.state_words(1024, 2560))
                                    chunk, lane = divmod(physical, 2560)
                                    self.assertLess(lane, 1024, 'drain overwrites P/M/V')
                                    targets.append(chunk * 1024 + lane)
                            self.assertEqual(sources, targets)
                            for target in targets:
                                self.assertNotIn(target, seen)
                                seen.add(target)
                self.assertEqual(seen, set(range(cin * cout * kernel ** 2)))

    def test_pixel_inverse_drains_preserve_original_columns_and_descriptor_limits(self):
        for channels,pixels,cout in ((3,6,4),(65,4,17),(64,32,9),(129,3,129),(64,64,3)):
            cin=channels*pixels
            padded=(channels+63)//64*64
            spec=FlatOutput(cin,cout,1,pixel_channels=channels,pixels=pixels)
            chunks=(padded*pixels+63)//64
            for raw in (False,True):
                seen=set()
                for ci_pass in range((chunks+1)//2):
                    for co_pass in range((cout+127)//128):
                        drains=(RawFlatCopy(cin,cout,1,ci_pass,co_pass,pixel_channels=channels,pixels=pixels).drains(s2_columns=())
                                if raw else spec.drains(chunks=chunks,cochunks=(cout+63)//64,ci_pass=ci_pass,co_pass=co_pass,
                                                        chunk=1024,object_words=2560))
                        for drain in drains:
                            self.assertLessEqual(len(drain.sinks)+int(raw),16)
                            co,blocks,lanes,_=drain.dimensions
                            sources=[]
                            for e,b,a in itertools.product(range(co[0]),range(blocks[0]),range(lanes[0])):
                                byte=drain.offset+e*co[1]+b*blocks[1]+a*lanes[1]
                                row,rem=divmod(byte//4,6144)
                                dx,rem=divmod(rem,2048)
                                cib,rem=divmod(rem,256)
                                cob,rem=divmod(rem,64)
                                ci_lane,co_lane=divmod(rem,8)
                                physical=(2*ci_pass+drain.column//3)*64+cib*8+ci_lane
                                pixel,channel=divmod(physical,padded)
                                self.assertLess(channel,channels)
                                self.assertLess(pixel,pixels)
                                self.assertEqual((drain.column%3,dx),(1,1))
                                co_index=co_pass*128+row*32+cob*8+co_lane
                                sources.append(co_index*cin+channel*pixels+pixel)
                            targets=[]
                            for sink in drain.sinks:
                                self.assertEqual(sink.stride,pixels)
                                for i in range(sink.values):
                                    physical=sink.offset+i*sink.stride
                                    chunk,lane=divmod(physical,2560)
                                    self.assertLess(lane,1024,'pixel drain overwrites P/M/V')
                                    self.assertLess(physical,spec.state_words(1024,2560))
                                    targets.append(chunk*1024+lane)
                            self.assertEqual(sources,targets)
                            self.assertFalse(seen.intersection(targets))
                            seen.update(targets)
                self.assertEqual(seen,set(range(cin*cout)))
        for options in (dict(pixel_channels=3),dict(pixels=6),dict(pixel_channels=3,pixels=7),
                        dict(pixel_channels=True,pixels=6),dict(pixel_channels=64,pixels=64)):
            with self.assertRaises(ValueError):
                FlatOutput(18,4,1,**options)

    def test_raw_snapshot_drains_complete_columns_before_reuse(self):
        from types import SimpleNamespace, ModuleType
        from unittest.mock import patch
        from dw_flat_output import emit_raw_snapshot
        dialect = ModuleType('aie.dialects.aie')
        dialect.DMAChannelDir = SimpleNamespace(MM2S='read', S2MM='write')
        transfers = ModuleType('split_transfers')
        transfers.frame = lambda buffer, length, offset: (buffer, length, offset)
        output = SimpleNamespace(offset=8192, frame=SimpleNamespace(frame_bytes=4*6144*4))
        memories = [SimpleNamespace(tile=f'm{i}', arena=f'arena{i}') for i in range(6)]
        program = SimpleNamespace(placement=SimpleNamespace(memory=SimpleNamespace(stage=lambda _:SimpleNamespace(frame=lambda _:output))),
                                  array=SimpleNamespace(memory=memories, shims=list(range(6))))
        events = []
        class Dma:
            def configure(self, tile, direction, channel, frames, **options):
                task = (tile, direction, channel, frames, options)
                events.append(('configure', task))
                return task
            def start(self, *tasks): events.append(('start', tasks))
            def retire_drained(self, tasks, tokens): events.append(('retire', tasks, tokens))
        with patch.dict(sys.modules, {'aie.dialects.aie':dialect, 'split_transfers':transfers}):
            emit_raw_snapshot(program, Dma(), 'raw', columns=6, values_per_column=4*6144)
            self.assertEqual(len(events), 24)
            for column in range(6):
                source, sink, start, retired = events[column*4:column*4+4]
                self.assertEqual(source[1], (f'm{column}', 'read', 1, [(f'arena{column}',4*6144*4,8192)], {}))
                self.assertEqual(sink[1], (column, 'write', 0, [('raw',4*6144,column*4*6144)], {'issue_token':True}))
                self.assertEqual(start, ('start',(source[1],sink[1])))
                self.assertEqual(retired, ('retire',[source[1],sink[1]],[sink[1]]))
            for columns, values in ((7,4*6144),(6,4*6144+1),(0,1),(True,1)):
                events.clear()
                with self.assertRaises(ValueError):
                    emit_raw_snapshot(program,Dma(),'raw',columns=columns,values_per_column=values)
                self.assertEqual(events,[])

    def test_invalid_or_mismatched_requests(self):
        for shape in [(0, 64), (64, 0), (-1, 3), (True, 4), (3, 4.0)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                FlatOutput(*shape)
        spec = FlatOutput(3, 64)
        good = dict(chunks=1, cochunks=1, ci_pass=0, co_pass=0, chunk=1024, object_words=2560)
        for key, value in [('chunks', 2), ('cochunks', 2), ('ci_pass', 1), ('co_pass', 1),
                           ('chunk', 3), ('object_words', 2048)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(spec.drains(**{**good, key: value}))
        self.assertEqual(spec.key('dw_g1_w10_c1_d1_p0_q0'), 'dw_g1_w10_c1_d1_p0_q0_F3x64')


if __name__ == '__main__':
    unittest.main()
