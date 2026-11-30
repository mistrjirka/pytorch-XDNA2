"""A dW stage must restore row-part locks after a whole-slot DMA copy."""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class DwInputLocksTest(unittest.TestCase):
    def test_actual_entry_restores_declared_second_input_depth_before_dispatch(self):
        path = Path(__file__).resolve().parents[1] / "xdna_train/_designs/weight_update.py"
        tree = ast.parse(path.read_text())
        entry = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dw_sequence")

        class InputsConfigured(Exception):
            pass

        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                free = {(column, 1, 10): 2 for column in range(8)}
                events = []
                array = SimpleNamespace()
                memory = SimpleNamespace(frame=lambda name: SimpleNamespace(frame=SimpleNamespace(depth=depth)))

                def write(address, value):
                    free[address] = value
                    events.append(("write", address, value))

                def dispatch(actual_array, values):
                    self.assertIs(actual_array, array)
                    for column in range(6):
                        self.assertEqual(free[column, 1, 10], depth * 4)
                        self.assertEqual(values(column, 0), (1, 32, 0, 0, 0, 0))
                    self.assertEqual(free[6, 1, 10], 2)
                    self.assertEqual(free[7, 1, 10], 2)
                    events.append(("dispatch",))

                def rings(*args):
                    self.assertEqual(events[-1], ("dispatch",))
                    raise InputsConfigured

                aie = ModuleType("aie.dialects.aie")
                aie.DMAChannelDir = SimpleNamespace()
                aiex = ModuleType("aie.dialects.aiex")
                aiex.npu_write32 = write
                profile = ModuleType("broadcast_split_dataflow")
                profile.INPUT_PARTS = 4
                profile.lock_value_address = lambda column, row, index: (column, row, index)
                scope = dict(SPG=32, DW_COLS=6, output_depth=lambda *args: None,
                             start_dispatch=dispatch, _dw_rings=rings)
                with patch.dict(sys.modules, {"aie.dialects.aie": aie, "aie.dialects.aiex": aiex,
                                              "broadcast_split_dataflow": profile}):
                    exec(compile(ast.Module(body=[entry], type_ignores=[]), str(path), "exec"), scope)
                    with self.assertRaises(InputsConfigured):
                        scope["dw_sequence"](array, None, None, None, None, groups=1, wp=4, chunks=1,
                                             cochunks=8, ci_pass=0, co_pass=0, x_rs=0, d_rs=0, s2=0,
                                             g_state=0, x_elems=1, d_elems=1, c_elems=1,
                                             core_layout=object(), memory_layout=memory)
                self.assertEqual(len(events), 7)


if __name__ == "__main__":
    unittest.main()
