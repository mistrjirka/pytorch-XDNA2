"""Target-address and profile-boundary contracts without IRON or hardware."""
from dataclasses import replace
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

# Import before patch.dict: it would drop numpy again, and numpy cannot reload.
import numpy  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from broadcast_split_dataflow import create_broadcast_split_array, lock_value_address
from stage_storage import FrameStorage, StageStorage, StorageType, plan_stage_storage


class BroadcastSplitDataflowTest(unittest.TestCase):
    def test_lock_addresses_follow_the_pinned_target_model(self):
        self.assertEqual(lock_value_address(0, 2, 4), 0x21F040)
        self.assertEqual(lock_value_address(0, 2, 6), 0x21F060)
        self.assertEqual(lock_value_address(0, 1, 2), 0x1C0020)
        self.assertEqual(lock_value_address(7, 5, 15), (7 << 25) | (5 << 20) | 0x1F0F0)
        self.assertEqual(lock_value_address(0, 0, 15), 0x140F0)
        for column, row, index in ((8, 2, 0), (0, 6, 0), (0, 2, 16), (0, 1, 64),
                                   (0, 1, -1), (0, 2, True)):
            with self.subTest(column=column, row=row, index=index), self.assertRaises(ValueError):
                lock_value_address(column, row, index)

    def test_parameter_buffers_stay_bus_aligned_and_clear_of_cursor_and_arena(self):
        core = plan_stage_storage((StageStorage("c", (FrameStorage("f", (64,), StorageType.BYTE),), 1024),),
                                  persistent_bytes=64)
        memory = plan_stage_storage((StageStorage("m", (FrameStorage("f", (64,), StorageType.BYTE),), 0),),
                                    persistent_bytes=0, capacity_bytes=524288)
        aie = types.ModuleType("aie.dialects.aie")
        for name in ("WireBundle", "buffer", "flow", "lock", "packetflow", "tile"):
            setattr(aie, name, Mock())
        modules = {"aie": types.ModuleType("aie"), "aie.dialects": types.ModuleType("aie.dialects"),
                   "aie.dialects.aie": aie}
        with patch.dict(sys.modules, modules):
            create_broadcast_split_array(core, memory, broadcast_columns=6,
                                         input_depth=2, second_depth=2, output_depth=1)
        # Split rows each take one input part: no zero-count acquire is needed.
        input_parts = [c.kwargs for c in aie.lock.call_args_list if c.kwargs == {"lock_id": 0, "init": 8}]
        self.assertEqual(len(input_parts), 8)
        parameters = [call.kwargs for call in aie.buffer.call_args_list if call.kwargs.get("use_write_rtp")]
        self.assertTrue(parameters)
        for params in parameters:
            self.assertEqual(params["address"] % 32, 0)
            self.assertGreaterEqual(params["address"], core.stack_bytes + 12)
            self.assertLessEqual(params["address"] + params["initial_value"].nbytes, core.arena_offset)

    def test_invalid_storage_and_depths_cannot_allocate_a_partial_array(self):
        core = plan_stage_storage((StageStorage("c", (FrameStorage("f", (64,), StorageType.BYTE),), 1024),),
                                  persistent_bytes=64)
        memory = plan_stage_storage((StageStorage("m", (FrameStorage("f", (64,), StorageType.BYTE),), 0),),
                                    persistent_bytes=0, capacity_bytes=524288)
        aie = types.ModuleType("aie.dialects.aie")
        for name in ("WireBundle", "buffer", "flow", "lock", "packetflow", "tile"):
            setattr(aie, name, Mock())
        modules = {"aie": types.ModuleType("aie"), "aie.dialects": types.ModuleType("aie.dialects"),
                   "aie.dialects.aie": aie}
        defaults = dict(broadcast_columns=6, input_depth=2, second_depth=2, output_depth=1)
        with patch.dict(sys.modules, modules):
            for kwargs in ({"broadcast_columns": 9}, {"broadcast_columns": 0}, {"input_depth": 16},
                           {"second_depth": True}, {"output_depth": -1}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    create_broadcast_split_array(core, memory, **(defaults | kwargs))
            for c, m in ((replace(core, stack_bytes=0), memory),
                         (replace(core, persistent_bytes=16), memory),
                         (replace(core, arena_bytes=65536), memory),
                         (core, replace(memory, arena_bytes=524352))):
                with self.subTest(core=c, memory=m), self.assertRaises(ValueError):
                    create_broadcast_split_array(c, m, **defaults)
        aie.buffer.assert_not_called()
        aie.tile.assert_not_called()


if __name__ == "__main__":
    unittest.main()
