"""Pinned runtime emission contracts without loading IRON or an NPU."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from enum import Enum
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from dma_program import DmaCapacityError, DmaFrame, DmaLocks, ProgramDma
from dma_resources import DmaChannel, DmaDirection


class NativeDirection(Enum):
    S2MM = 0
    MM2S = 1


def tile(row):
    return types.SimpleNamespace(col=types.SimpleNamespace(value=0), row=types.SimpleNamespace(value=row))


class DmaProgramTest(unittest.TestCase):
    def setUp(self):
        @contextmanager
        def bds(task):
            yield defaultdict(nullcontext)
        self.aie = types.ModuleType("aie.dialects.aie")
        self.aie.DMAChannelDir = NativeDirection
        self.aie.LockAction = types.SimpleNamespace(AcquireGreaterEqual="acquire", Release="release")
        for name in ("EndOp", "dma_bd", "next_bd", "use_lock"):
            setattr(self.aie, name, Mock())
        self.aiex = types.ModuleType("aie.dialects.aiex")
        self.aiex.bds = bds
        self.aiex.dma_configure_task = Mock(side_effect=lambda *a, **kw: object())
        self.events = []
        for name in ("dma_start_task", "npu_write32", "dma_await_task", "dma_free_task"):
            def record(*args, _name=name, **kwargs):
                self.events.append(_name)
            setattr(self.aiex, name, Mock(side_effect=record))
        modules = {"aie": types.ModuleType("aie"), "aie.dialects": types.ModuleType("aie.dialects"),
                   "aie.dialects.aie": self.aie, "aie.dialects.aiex": self.aiex}
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_dimensions_use_the_pinned_list_boundary_and_zero_acquires_are_rejected(self):
        with self.assertRaises(ValueError):
            DmaLocks("free", "filled", 0, 1)
        dma = ProgramDma()
        frame = DmaFrame(object(), 16, locks=DmaLocks("free", "filled", 1, 0),
                         dimensions=((4, 8), (4, 1)))
        dma.configure(tile(2), NativeDirection.S2MM, 0, (frame,))
        self.assertEqual(self.aie.dma_bd.call_args.kwargs["dimensions"], [(4, 8), (4, 1)])
        self.assertIsInstance(self.aie.dma_bd.call_args.kwargs["dimensions"], list)
        self.assertEqual(self.aie.dma_bd.call_args.kwargs["bd_id"], 0)
        self.assertEqual(self.aie.use_lock.call_args_list[0].kwargs["value"], 1)
        self.assertEqual(self.aie.use_lock.call_args_list[1].kwargs["value"], 0)

    def test_memtile_start_preserves_six_bit_ids_and_retirement_awaits_before_reuse(self):
        dma = ProgramDma()
        channel = DmaChannel(0, 1, DmaDirection.MM2S, 3)
        dma.resources.reserve(channel, 8)
        mem = dma.configure(tile(1), NativeDirection.MM2S, 3, (DmaFrame(object(), 16),), repeat_count=2)
        out = dma.configure(tile(0), NativeDirection.S2MM, 0, (DmaFrame(object(), 48),), issue_token=True)
        dma.start(mem, out)
        self.aiex.npu_write32.assert_called_once_with(address=(1 << 20) | 0xA064C, value=32 | (2 << 16))
        self.aiex.dma_start_task.assert_called_once_with(out.operation)
        dma.retire_drained((mem, out), (out,))
        self.assertEqual(self.events[-2:], ["dma_await_task", "dma_free_task"])
        self.assertEqual(dma.resources.reserve(channel, 1).descriptors, (32,))

    def test_sources_retire_only_awaited_shim_inputs(self):
        dma = ProgramDma()
        read = dma.configure(tile(0), NativeDirection.MM2S, 0, (DmaFrame(object(), 16),), issue_token=True)
        quiet = dma.configure(tile(0), NativeDirection.MM2S, 1, (DmaFrame(object(), 16),))
        out = dma.configure(tile(0), NativeDirection.S2MM, 0, (DmaFrame(object(), 16),), issue_token=True)
        dma.start(read, quiet, out)
        for tasks in ((quiet,), (out,), (read, read), ()):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                dma.retire_sources(tasks)
        self.aiex.dma_await_task.assert_not_called()
        dma.retire_sources((read,))
        self.assertEqual(dma.resources.reserve(read.lease.channel, 1).descriptors, read.lease.descriptors)

    def test_rings_queue_entries_within_the_channel_queue_and_retire_with_drains(self):
        dma = ProgramDma()
        ring = dma.configure_ring(tile(2), NativeDirection.S2MM, 0, (DmaFrame(object(), 16), DmaFrame(object(), 16)))
        with self.assertRaises(ValueError):
            dma.start(ring)
        dma.queue_ring(ring, 600)  # 256 + 256 + 88 passes: three entries
        writes = [c.kwargs for c in self.aiex.npu_write32.call_args_list]
        self.assertEqual([w["value"] >> 16 for w in writes], [255, 255, 87])
        self.assertEqual({w["address"] for w in writes}, {(2 << 20) | 0x1DE04})
        with self.assertRaises(DmaCapacityError):
            dma.queue_ring(ring, 257)  # two more entries: all or none
        self.assertEqual(len(self.aiex.npu_write32.call_args_list), 3)
        dma.queue_ring(ring, 1)
        with self.assertRaises(DmaCapacityError):
            dma.queue_ring(ring, 1)
        dma.ring_progress(ring, 511)  # the first entry ends at pass 256
        dma.queue_ring(ring, 1)
        out = dma.configure(tile(0), NativeDirection.S2MM, 0, (DmaFrame(object(), 16),), issue_token=True)
        dma.start(out)
        dma.retire_drained((ring, out), (out,))
        self.assertEqual(dma.resources.reserve(ring.lease.channel, 2).descriptors, ring.lease.descriptors)

    def test_invalid_drains_cannot_release_live_reservations(self):
        dma = ProgramDma()
        task = dma.configure(tile(0), NativeDirection.S2MM, 0, (DmaFrame(object(), 16),))
        dma.start(task)
        for drains in ((), (task,), (task, task)):
            with self.subTest(drains=drains), self.assertRaises(ValueError):
                dma.retire_drained((task,), drains)
        self.aiex.dma_await_task.assert_not_called()
        self.aiex.dma_free_task.assert_not_called()
        dma.resources.require_active((task.lease,))

    def test_invalid_queue_fields_fail_before_creating_a_task(self):
        dma = ProgramDma()
        for kwargs in ({"repeat_count": 256}, {"repeat_count": -1}, {"issue_token": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                dma.configure(tile(0), NativeDirection.S2MM, 0, (DmaFrame(object(), 16),), **kwargs)
        with self.assertRaises(ValueError):
            dma.configure(tile(1), NativeDirection.S2MM, 0, (DmaFrame(object(), 16),), issue_token=True)
        self.aiex.dma_configure_task.assert_not_called()


if __name__ == "__main__":
    unittest.main()
