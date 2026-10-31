"""Queue and copy-pattern contracts without importing IRON or using hardware."""
import ast
from collections import deque
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

DESIGNS = Path(__file__).resolve().parents[1] / "xdna_train/_designs"
sys.path.insert(0, str(DESIGNS))
from split_transfers import frame


def helpers(**bindings):
    # The build function's pure helpers close over the emitter. Execute their
    # actual definitions with a queue recorder rather than loading IRON.
    path = DESIGNS / "window_shared.py"
    module = ast.parse(path.read_text())
    build = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "build_shared_window")
    code = ast.Module(body=[n for n in build.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                           and n.name in ("ChannelRing", "tap_slice", "transferred", "group_frame_bounds")], type_ignores=[])
    scope = {"np": np, "frame": frame, **bindings}
    exec(compile(code, str(path), "exec"), scope)
    return SimpleNamespace(**scope)


class QueueRecorder:
    def __init__(self):
        self.rings, self.calls, self.peak = [], [], 0

    def configure_ring(self, tile, direction, channel, frames):
        ring = SimpleNamespace(frames=frames, queued=0, ends=deque())
        self.rings.append(ring)
        return ring

    def queue_ring(self, ring, passes):
        runs = [min(256, passes - start) for start in range(0, passes, 256)]
        if len(ring.ends) + len(runs) > 4:
            raise ValueError("DMA queue overflow")
        for n in runs:
            ring.queued += n
            ring.ends.append(ring.queued)
        self.peak = max(self.peak, len(ring.ends))
        self.calls.append((ring, passes))

    def ring_progress(self, ring, passes):
        while ring.ends and ring.ends[0] <= passes:
            ring.ends.popleft()


class ChannelRingTest(unittest.TestCase):
    def setUp(self):
        self.dma = QueueRecorder()
        self.ChannelRing = helpers(dma=self.dma).ChannelRing

    def test_odd_tail_starts_at_slot_zero_without_requeueing_whole_slots(self):
        ring = self.ChannelRing(("B", 0), None, None, 1, 9, 2, lambda slot: [slot])
        self.assertEqual(ring.ring.frames, [0, 1])
        self.assertEqual(ring.last.frames, [0])
        ring.ensure(1)
        ring.ensure(2)
        self.assertEqual([passes for _, passes in self.dma.calls], [1])
        ring.ensure(3)
        ring.progress(2)
        ring.ensure(8)
        ring.ensure(9)
        before = len(self.dma.calls)
        ring.ensure(9)
        self.assertEqual(len(self.dma.calls), before)
        self.assertEqual(ring.ring.queued, 4)
        self.assertEqual(ring.last.queued, 1)
        ring.progress(9)
        self.assertFalse(any(r.ends for r in ring.tasks))

    def test_long_tiles_queue_parts_and_release_only_completed_groups(self):
        ring = self.ChannelRing(("C", 0), None, None, 0, 137, 1, lambda slot: [slot], factor=16)
        for n in range(1, 138):
            ring.ensure(n)
            if n > 1:
                ring.progress(n - 1)
        ring.progress(137)
        self.assertEqual(ring.ring.queued, 137 * 16)
        self.assertIsNone(ring.last)
        self.assertEqual(self.dma.peak, 2)
        self.assertFalse(ring.ring.ends)

    def test_narrow_groups_queue_two_fills_once_even_with_an_odd_geometry_object(self):
        helper = helpers(dma=self.dma)
        ops = []
        for group in range(7):
            ops.append(SimpleNamespace(kind="group", group=group))
            for n in (19 if group == 0 else 18, 18):
                ops.append(SimpleNamespace(kind="fill", group=group, fifo=("B", 0), chain=None,
                                           tap=SimpleNamespace(sizes=(1, 1, 1, n))))
        bounds = helper.group_frame_bounds(ops, {"B": 1})
        self.assertEqual(bounds[0]["B", 0], 37)
        self.assertEqual(bounds[6]["B", 0], 253)
        ring = self.ChannelRing(("B", 0), None, None, 1, 253, 2, lambda slot: [slot])
        for group in range(7):
            if group >= 2:
                ring.progress(bounds[group - 2]["B", 0])
            ring.ensure(bounds[group]["B", 0])
        ring.progress(253)
        self.assertEqual(ring.ring.queued, 126)
        self.assertEqual(ring.last.queued, 1)
        self.assertLessEqual(self.dma.peak, 3)
        self.assertFalse(any(r.ends for r in ring.tasks))

    def test_out_of_contract_demand_does_not_queue_anything(self):
        ring = self.ChannelRing(("A", 0), None, None, 0, 5, 1, lambda slot: [slot])
        with self.assertRaisesRegex(ValueError, "exceed"):
            ring.ensure(6)
        self.assertEqual(self.dma.calls, [])


class CopySliceTest(unittest.TestCase):
    def test_slices_preserve_order_across_rows_images_and_iteration_boundaries(self):
        tap = SimpleNamespace(sizes=(3, 5, 7, 64), strides=(9000, 1500, 100, 1), offset=32)
        offsets = [tap.offset + sum(i * s for i, s in zip(index, tap.strides))
                   for index in itertools.product(*(range(n) for n in tap.sizes))]
        slice_tap = helpers().tap_slice
        for begin, end in ((0, len(offsets)), (128, 1792), (256, 512), (2048, 6144)):
            with self.subTest(begin=begin, end=end):
                parts = slice_tap("buffer", tap, begin, end)
                got = []
                for part in parts:
                    dims = part.dimensions
                    self.assertLessEqual(len(dims), 3)
                    got.extend(part.offset + sum(i * stride for i, (_, stride) in zip(index, dims))
                               for index in itertools.product(*(range(n) for n, _ in dims)))
                self.assertEqual(got, offsets[begin:end])
                self.assertEqual(sum(part.length for part in parts), end - begin)

    def test_complete_rows_stay_rectangular_within_the_shim_descriptor_bank(self):
        tap = SimpleNamespace(sizes=(8, 48, 48, 64), strides=(160000, 6400, 128, 1), offset=0)
        slice_tap = helpers().tap_slice
        chunk = 512 * 256
        # A per-row expansion used 44 BDs for the first interval. That forced
        # tiny copy tasks and made a U-Net stream exceed 14 MiB instructions.
        for begin in range(0, 8 * 48 * 48 * 64, chunk):
            parts = slice_tap("buffer", tap, begin, min(begin + chunk, 8 * 48 * 48 * 64))
            self.assertLessEqual(len(parts), 4)



if __name__ == "__main__":
    unittest.main()
