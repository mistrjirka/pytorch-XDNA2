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
from dma_program import DmaCapacityError, DmaFrame, DmaLocks, ProgramDma, ResidentDmaWave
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
        for name in ("dma_start_task", "npu_write32", "npu_maskwrite32", "dma_await_task", "dma_free_task", "npu_sync", "npu_address_patch"):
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

    def test_chain_replay_addresses_and_mm2s_sync(self):
        dma = ProgramDma()
        source = dma.configure(tile(0), NativeDirection.MM2S, 1,
                               (DmaFrame(object(), 16), DmaFrame(object(), 16)), issue_token=True)
        dma.start(source)
        dma.sync_shim_token(source)
        self.aiex.npu_sync.assert_called_once_with(column=0,row=0,direction=1,channel=1,column_num=1,row_num=1)
        with self.assertRaises(ValueError):
            dma.replay_shim_chain(source, ((3,64),))
        with self.assertRaises(ValueError):
            dma.replay_shim_chain(source, ((3,64),(1,2)))
        self.aiex.npu_address_patch.assert_not_called()
        dma.replay_shim_chain(source, ((3,64),(1,128)), repeat_count=63)
        self.assertEqual([c.kwargs for c in self.aiex.npu_address_patch.call_args_list],
                         [dict(addr=0x1D004,arg_idx=3,arg_plus=64),dict(addr=0x1D024,arg_idx=1,arg_plus=128)])
        self.aiex.npu_write32.assert_called_once_with(address=0x1D21C,value=(63<<16)|(1<<31))
        dma.sync_shim_token(source)
        dma.free_synced((source,))
        self.assertFalse(dma.resources._leases)

    def test_resident_replay_uses_runtime_port_and_rejects_foreign_buffer(self):
        dtype = types.SimpleNamespace(element_type='bf16')
        source, unused, target, foreign = (Mock(type=dtype) for _ in range(4))
        block = types.SimpleNamespace(arguments=(source, unused, target), owner=types.SimpleNamespace(
            operation=types.SimpleNamespace(name='aie.runtime_sequence')))
        ir = types.ModuleType('aie.ir')
        ir.InsertionPoint = types.SimpleNamespace(current=types.SimpleNamespace(block=block))
        with patch.dict(sys.modules, {'aie.ir': ir}):
            wave = ResidentDmaWave(ProgramDma())

        def replay(buffer, offset):
            wave.launch(((tile(0), NativeDirection.S2MM, 0, (DmaFrame(buffer, 16, offset),), 0, True),), (0,))

        with self.assertRaisesRegex(ValueError, 'not a declared runtime_sequence argument'):
            replay(foreign, 0)
        self.aiex.dma_configure_task.assert_not_called()
        replay(target, 0)
        replay(target, 32)
        self.aiex.dma_configure_task.assert_called_once()
        self.aiex.npu_address_patch.assert_called_once_with(addr=0x1D004, arg_idx=2, arg_plus=64)
        wave.finish()

    def test_remapped_reconfiguration_is_opt_in_and_precedes_start(self):
        buf = Mock(type=types.SimpleNamespace(element_type='bf16'))
        dma = ProgramDma()
        dma.resident_sequence_arguments = (buf,)
        wave = ResidentDmaWave(dma)
        def specs(length):
            return ((tile(0), NativeDirection.S2MM, 0, (DmaFrame(buf, length),), 0, True),)
        remap = lambda port, offset: (5 + port, (1 << 28) + offset)
        with self.assertRaisesRegex(ValueError, 'previously fenced shim template'):
            wave.launch(specs(16), (0,), remap=remap, remap_on_config=True)
        self.aiex.dma_configure_task.assert_not_called()
        wave.launch(specs(16), (0,), synchronize=False)
        with self.assertRaisesRegex(ValueError, 'no terminal fence'):
            wave.launch(specs(32), (0,), remap=remap, remap_on_config=True)
        self.aiex.npu_address_patch.assert_not_called()
        wave.fence()
        with self.assertRaisesRegex(ValueError, 'preconfigured matching template'):
            wave.launch(specs(32), (0,), remap=remap)
        self.aiex.npu_address_patch.assert_not_called()
        self.events.clear()
        wave.launch(specs(32), (0,), remap=remap, remap_on_config=True)
        self.aiex.npu_address_patch.assert_called_once_with(addr=0x1D004, arg_idx=5, arg_plus=1 << 28)
        self.assertEqual(self.events, ['dma_free_task', 'npu_address_patch', 'dma_start_task', 'npu_sync'])
        with self.assertRaisesRegex(ValueError, 'requires a remap'):
            wave.launch(specs(32), (0,), remap_on_config=True)
        wave.finish()

    def test_remapped_reconfiguration_rejects_an_unfenced_tokenless_wave(self):
        buf = Mock(type=types.SimpleNamespace(element_type='bf16'))
        dma = ProgramDma()
        dma.resident_sequence_arguments = (buf,)
        wave = ResidentDmaWave(dma)
        wave.launch(((tile(0), NativeDirection.MM2S, 0, (DmaFrame(buf, 16),), 0, False),), ())
        with self.assertRaisesRegex(ValueError, 'previously fenced shim template'):
            wave.launch(((tile(0), NativeDirection.MM2S, 0, (DmaFrame(buf, 32),), 0, False),), (),
                        remap=lambda port, offset: (5 + port, offset), remap_on_config=True)
        self.aiex.npu_address_patch.assert_not_called()
        wave.finish()

    def test_resident_length_update_requires_exact_task_fence(self):
        buf = Mock(type=types.SimpleNamespace(element_type='ui8'))
        block = types.SimpleNamespace(arguments=(buf,), owner=types.SimpleNamespace(
            operation=types.SimpleNamespace(name='aie.runtime_sequence')))
        ir = types.ModuleType('aie.ir')
        ir.InsertionPoint = types.SimpleNamespace(current=types.SimpleNamespace(block=block))
        with patch.dict(sys.modules, {'aie.ir': ir}):
            wave = ResidentDmaWave(ProgramDma())
        events = Mock()
        events.attach_mock(self.aiex.npu_sync, 'sync')
        events.attach_mock(self.aiex.npu_write32, 'write')
        def launch(length, wait):
            wave.launch(((tile(0),NativeDirection.MM2S,1,(DmaFrame(buf,length),),0,True),),
                        (0,),synchronize=wait,update_linear_lengths=True)
        launch(16,False)
        with self.assertRaisesRegex(ValueError,'no terminal fence'):
            launch(32,True)
        self.aiex.npu_write32.assert_not_called()
        with self.assertRaisesRegex(ValueError,'exact shim task'):
            wave._update_fields(((8,),))
        self.aiex.npu_write32.assert_not_called()
        wave.fence()
        launch(32,True)
        self.assertEqual([event[0] for event in events.mock_calls], ['sync','write','write','sync'])
        self.assertEqual(events.mock_calls[1].kwargs,dict(address=0x1D000,value=8))
        self.assertEqual(events.mock_calls[0].kwargs['channel'],1)
        launch(32,True)
        self.assertEqual(self.aiex.npu_write32.call_count,3)  # unchanged length: push only
        self.aiex.dma_configure_task.assert_called_once()
        wave.finish()

    def test_resident_chain_end_requires_exact_task_fence(self):
        buf = Mock(type=types.SimpleNamespace(element_type='ui8'))
        block = types.SimpleNamespace(arguments=(buf,), owner=types.SimpleNamespace(
            operation=types.SimpleNamespace(name='aie.runtime_sequence')))
        ir = types.ModuleType('aie.ir')
        ir.InsertionPoint = types.SimpleNamespace(current=types.SimpleNamespace(block=block))
        with patch.dict(sys.modules, {'aie.ir': ir}):
            wave = ResidentDmaWave(ProgramDma())
        def launch(count, wait):
            frames=tuple(DmaFrame(buf,16,16*i) for i in range(count))
            wave.launch(((tile(0),NativeDirection.MM2S,1,frames,0,True),),(0,),
                        synchronize=wait,update_linear_lengths=True,linear_bank=4)
        launch(2,False)
        self.assertEqual(self.events[:2], ['npu_maskwrite32','dma_start_task'])
        self.aiex.npu_maskwrite32.assert_called_once_with(address=0x1D03C,mask=0x1f<<26,value=0)
        with self.assertRaisesRegex(ValueError,'exact shim task'):
            wave._update_fields(((4,4,4,4),),(1,))
        self.assertEqual(self.aiex.npu_maskwrite32.call_count,1)
        wave.fence()
        launch(1,True)
        self.assertEqual(self.events[2:],['npu_sync','npu_maskwrite32','npu_maskwrite32','npu_write32','npu_sync'])
        self.assertEqual(self.aiex.npu_maskwrite32.call_args.kwargs,dict(address=0x1D01C,mask=0x1f<<26,value=0))
        launch(4,True)
        self.assertEqual(self.aiex.dma_configure_task.call_count,1)
        self.assertEqual(self.aie.dma_bd.call_count,4)
        wave.finish()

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

    def test_object_broadcast_claim_requires_fence_for_sender_and_peers(self):
        dma=ProgramDma()
        frame=(DmaFrame(object(),16),)
        for owner in ('float_ce_log','dense_window','float_ce_nll'):
            dma.begin_object_route(owner)
            sender=dma.configure(tile(1),NativeDirection.MM2S,2,frame)
            peer=dma.configure(tile(2),NativeDirection.S2MM,1,frame)
            dst=dma.configure(tile(0),NativeDirection.S2MM,0,frame,issue_token=True)
            dma.start(sender,peer,dst)
            with self.assertRaisesRegex(ValueError,'route overlap'):
                dma.begin_object_route('other stage')
            with self.assertRaisesRegex(ValueError,'not fenced'):
                dma.end_object_route(owner)
            dma.retire_drained((sender,peer,dst),(dst,))
            dma.end_object_route(owner)
        self.assertEqual(self.events.count('dma_await_task'),3)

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
