"""Exclusive stages share storage, never live frames or cursor state."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from arena_port import ArenaPort, validate_arena_frame
from stage_storage import (FramePlacement, FrameStorage, StageStorage, StorageOverflow,
                           StoragePlan, StorageType, plan_stage_storage)


class StageStorageTest(unittest.TestCase):
    def test_exclusive_profiles_use_the_maximum_not_the_sum(self):
        a = StageStorage("a", (FrameStorage("in", (100,), StorageType.BYTE, 2),), 1024)
        b = StageStorage("b", (FrameStorage("in", (200,), StorageType.BYTE, 2),), 2048)
        plan = plan_stage_storage((a, b), persistent_bytes=32)
        self.assertIsInstance(plan, StoragePlan)
        self.assertEqual(plan.arena_bytes, 512)
        self.assertEqual(plan.required_bytes, 512 + 2048 + 64)
        self.assertEqual(plan.stage("a").frame("in").offset, plan.stage("b").frame("in").offset)

    def test_frames_and_slots_are_disjoint_and_aligned_within_a_stage(self):
        frames = tuple(FrameStorage(str(i), (n,), StorageType.BYTE, depth, alignment)
                       for i, (n, depth, alignment) in enumerate(((65, 2, 64), (127, 3, 128), (17, 1, 32))))
        plan = plan_stage_storage((StageStorage("p", frames, 1024),), persistent_bytes=0)
        prior = 0
        for placed in plan.stage("p").frames:
            self.assertGreaterEqual(placed.offset, prior)
            for slot in range(placed.frame.depth):
                offset = placed.slot_offset(slot)
                self.assertEqual((plan.arena_offset + offset) % placed.frame.alignment, 0)
                self.assertLessEqual(offset + placed.frame.frame_bytes, placed.end)
            prior = placed.end

    def test_arena_base_alignment_counts_toward_capacity(self):
        stage = StageStorage("p", (FrameStorage("data", (128,), StorageType.BYTE, alignment=256),), 64)
        plan = plan_stage_storage((stage,), persistent_bytes=64)
        self.assertEqual(plan.arena_offset, 256)
        self.assertEqual(plan.required_bytes, 512)
        self.assertEqual(plan_stage_storage((stage,), persistent_bytes=64, capacity_bytes=448),
                         StorageOverflow(512, 448))

    def test_memory_tile_profiles_need_no_core_stack(self):
        stage = StageStorage("memory", (FrameStorage("state", (81920,), StorageType.BYTE, 2),), 0)
        plan = plan_stage_storage((stage,), persistent_bytes=0, capacity_bytes=524288)
        self.assertEqual(plan.stack_bytes, 0)
        self.assertEqual(plan.arena_offset, 0)
        self.assertEqual(plan.required_bytes, 163840)
        with self.assertRaises(ValueError):
            StageStorage("bad", stage.frames, -1)

    def test_stack_and_persistent_storage_can_force_a_partition(self):
        stage = StageStorage("p", (FrameStorage("data", (2048,), StorageType.BYTE),), 1024)
        result = plan_stage_storage((stage,), persistent_bytes=1, capacity_bytes=3072)
        self.assertEqual(result, StorageOverflow(3136, 3072))

    def test_real_engine_storage_proposal_accounts_for_different_stack_peaks(self):
        dw = StageStorage("dw", (FrameStorage("x", (66, 64), StorageType.BF16, 2),
                                 FrameStorage("dy", (64, 32), StorageType.BF16, 2),
                                 FrameStorage("c", (6144,), StorageType.F32),
                                 FrameStorage("scratch", (256,), StorageType.BFP8)), 0xC00)
        adam = StageStorage("adam", (FrameStorage("state", (5120,), StorageType.BF16, 2),
                                     FrameStorage("out", (3072,), StorageType.BF16, 2),
                                     FrameStorage("params", (8,), StorageType.F32)), 0x2000)
        plan = plan_stage_storage((dw, adam), persistent_bytes=128)
        self.assertIsInstance(plan, StoragePlan)
        self.assertEqual(plan.arena_bytes, 51968)
        self.assertEqual(plan.required_bytes, 51968 + 8192 + 128)
        self.assertGreater(sum(p.arena_bytes for p in plan.stages) + plan.stack_bytes, 65536)

    def test_unknown_invalid_and_duplicate_requirements_are_rejected(self):
        for shape in ((), (0,), (-1,), (None,), (True,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                FrameStorage("bad", shape, StorageType.BYTE)
        for kwargs in ({"alignment": 3}, {"depth": 0}, {"depth": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FrameStorage("bad", (1,), StorageType.BYTE, **kwargs)
        with self.assertRaises(ValueError):
            FrameStorage("bad", (1,), "unknown")
        frame = FrameStorage("x", (1,), StorageType.BYTE)
        stage = StageStorage("p", (frame,), 1024)
        with self.assertRaises(ValueError):
            StageStorage("p", (frame, frame), 1024)
        for stages, persistent in (((), 0), ((stage, stage), 0), ((stage,), None), ((stage,), -1)):
            with self.subTest(stages=stages, persistent=persistent), self.assertRaises(ValueError):
                plan_stage_storage(stages, persistent_bytes=persistent)
        with self.assertRaises(ValueError):
            FramePlacement(frame, 0).slot_offset(1)
        with self.assertRaises(ValueError):
            FramePlacement(frame, 1)


def fake_buffer(shape, dtype):
    return types.SimpleNamespace(type=types.SimpleNamespace(shape=shape, element_type=dtype))


class Cursor:
    type = types.SimpleNamespace(shape=(3,), element_type="i32")

    def __init__(self):
        self.values = [7, 9, 11]

    def __getitem__(self, index):
        return self.values[index]

    def __setitem__(self, index, value):
        self.values[index] = value


class ArenaPortTest(unittest.TestCase):
    def setUp(self):
        self.frame = FramePlacement(FrameStorage("in", (16,), StorageType.I32, 2), 0)
        self.arena = fake_buffer((128,), "i8")

    def test_invalid_arenas_frames_and_cursors_are_rejected(self):
        for arena in (fake_buffer((128,), "i32"), fake_buffer((16, 8), "i8"), fake_buffer((64,), "i8")):
            with self.subTest(arena=arena), self.assertRaises(ValueError):
                validate_arena_frame(arena, self.frame)
        for cursor in (fake_buffer((3,), "bf16"), fake_buffer((1, 3), "i32")):
            with self.subTest(cursor=cursor), self.assertRaises(ValueError):
                ArenaPort(self.arena, self.frame, "filled", "free", cursor, 0)
        for index in (-1, 3, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ArenaPort(self.arena, self.frame, "filled", "free", Cursor(), index)
        partial_word = FramePlacement(FrameStorage("in", (3,), StorageType.BYTE), 0)
        with self.assertRaises(ValueError):
            ArenaPort(self.arena, partial_word, "filled", "free", Cursor(), 0)

    def test_odd_frame_counts_reset_to_the_dma_slot_without_touching_other_ports(self):
        cursor, events = Cursor(), []
        port = ArenaPort(self.arena, self.frame, "filled", "free", cursor, 1)
        dialect = types.ModuleType("aie.dialects.aie")
        dialect.LockAction = types.SimpleNamespace(AcquireGreaterEqual="acquire", Release="release")
        dialect.use_lock = lambda lock, action, *, value: events.append((action, lock, value))
        modules = {"aie": types.ModuleType("aie"), "aie.dialects": types.ModuleType("aie.dialects"),
                   "aie.dialects.aie": dialect,
                   "aie.dialects.arith": types.SimpleNamespace(select=lambda c, t, f: t if c else f),
                   "aie.extras.dialects.arith": types.SimpleNamespace(constant=lambda value, kind: value),
                   "aie.ir": types.SimpleNamespace(IntegerType=types.SimpleNamespace(get_signless=lambda bits: bits))}
        with patch.dict(sys.modules, modules), patch("arena_port.frame_view", side_effect=lambda a, p, s: ("slot", s)):
            port.reset()
            for slot in (0, 1, 0, 1, 0):
                self.assertEqual(port.acquire(1), ("slot", slot))
                port.release(1)
            self.assertEqual(cursor.values, [7, 1, 11])
            port.reset()
            self.assertEqual(port.acquire(1), ("slot", 0))
            self.assertEqual(cursor.values, [7, 0, 11])
            for count in (0, 2, True, 1.0):
                before = list(events)
                with self.subTest(count=count), self.assertRaises(ValueError):
                    port.acquire(count)
                with self.subTest(count=count), self.assertRaises(ValueError):
                    port.release(count)
                self.assertEqual(events, before)
        self.assertEqual(events[:10], [("acquire", "filled", 1), ("release", "free", 1)] * 5)


if __name__ == "__main__":
    unittest.main()
