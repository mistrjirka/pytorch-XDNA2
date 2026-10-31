"""Worker completion is independent of an engine's numerical output locks."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from stage_barriers import worker_completion
from stage_storage import FrameStorage, StageStorage, StorageType, plan_stage_storage
from test_dma_program import NativeDirection


class Recorder:
    def __init__(self):
        self.tasks = []

    def configure(self, tile, direction, channel, frames, **options):
        task = types.SimpleNamespace(tile=tile, direction=direction, channel=channel, frames=frames, options=options)
        self.tasks.append(task)
        return task


class WorkerBarrierTest(unittest.TestCase):
    def setUp(self):
        self.array = types.SimpleNamespace(
            shims=[("shim", c) for c in range(8)],
            cores=[[types.SimpleNamespace(tile=(c, r + 2), arena=f"core-{c}-{r}") for r in range(4)] for c in range(8)],
            memory=[types.SimpleNamespace(tile=(c, 1), arena=f"memory-{c}", locks=tuple(f"m{c}-{i}" for i in range(12)))
                    for c in range(8)])
        self.done = {(c, r): f"done-{c}-{r}" for c in range(8) for r in range(4)}
        self.direction = types.ModuleType("aie.dialects.aie")
        self.direction.DMAChannelDir = NativeDirection
        modules = {"aie": types.ModuleType("aie"), "aie.dialects": types.ModuleType("aie.dialects"),
                   "aie.dialects.aie": self.direction}
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def layouts(self, dtype, count):
        core = plan_stage_storage((StageStorage("stage", (FrameStorage("in", (16,), StorageType.BYTE), FrameStorage("out", (count,), dtype)), 64),),
                                  persistent_bytes=0).stage("stage")
        memory = plan_stage_storage((StageStorage("stage", (FrameStorage("in", (2048,), StorageType.BYTE), FrameStorage("out", (4, count), dtype)), 0),),
                                    persistent_bytes=0, capacity_bytes=524288).stage("stage")
        return core, memory

    def test_every_tail_uses_done_and_gathers_a_full_128_byte_marker_region(self):
        for dtype, count in ((StorageType.BF16, 8192), (StorageType.F32, 6144)):
            with self.subTest(dtype=dtype):
                core, memory = self.layouts(dtype, count)
                dma = Recorder()
                tasks, drains = worker_completion(dma, self.array, core, memory, self.done, "target", 1024, element_bytes=2)
                self.assertEqual(len(tasks), 80)
                self.assertEqual(len(drains), 8)
                for column in range(8):
                    for row in range(4):
                        task = next(t for t in tasks if t.tile == (column, row + 2))
                        marker = task.frames[0]
                        self.assertEqual((task.channel, marker.length, marker.offset), (0, 4, core.frame("out").offset))
                        self.assertEqual(marker.locks.acquire, self.done[column, row])
                        self.assertEqual((marker.locks.acquire_value, marker.locks.release_value), (1, 0))
                    self.assertTrue(drains[column].options["issue_token"])
                    self.assertEqual((drains[column].frames[0].offset, drains[column].frames[0].length),
                                     (1024 + 8 * column, 8))
                self.assertEqual(sum(t.frames[0].length * 2 for t in drains), 128)

    def test_missing_tail_lock_is_rejected_before_reserving_descriptors(self):
        core, memory = self.layouts(StorageType.F32, 6144)
        del self.done[7, 3]
        dma = Recorder()
        with self.assertRaisesRegex(ValueError, "every core"):
            worker_completion(dma, self.array, core, memory, self.done, "target", 0, element_bytes=2)
        self.assertEqual(dma.tasks, [])


if __name__ == "__main__":
    unittest.main()
