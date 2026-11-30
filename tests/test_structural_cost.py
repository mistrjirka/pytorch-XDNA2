"""Receipt/checker contracts; no backend, compiler or device imports."""
import unittest
from unittest.mock import patch

from _structural_dma_cost import missing_dma
from capture_model_crossings import measure_step
from check_structural_cost import growth


class CaptureStepTest(unittest.TestCase):
    def test_times_and_costs_exclude_prep_previous_step_and_receipt_work(self):
        class Backend:
            def __init__(self):
                self.wall, self.cpu, self.actions = 0, 0, 99

            def synchronize(self):
                self.wall += 10
                self.cpu += 1
                self.actions += 1   # Deferred work is accounted before reset/after run.

            def reset_mapped_cpu_stats(self):
                self.wall += 3
                self.cpu += 2
                self.actions = 0

            def allocator_stats(self):
                self.wall += 8
                self.cpu += 6
                return 'before'

            def executor_cost_stats(self):
                self.wall += 4
                self.cpu += 3
                return {'stage': {'actions': self.actions}}

            def run(self, actions):
                self.wall += 15
                self.cpu += 7
                self.actions += actions
                return 'loss'

        backend = Backend()
        with patch('capture_model_crossings.time.perf_counter', lambda: backend.wall), \
             patch('capture_model_crossings.time.process_time', lambda: backend.cpu):
            first = measure_step(backend, lambda: backend.run(2))
            second = measure_step(backend, lambda: backend.run(7), before_step=backend.allocator_stats)
        self.assertEqual(first, ('loss', None, 25, 8, {'stage': {'actions': 3}}))
        self.assertEqual(second, ('loss', 'before', 25, 8, {'stage': {'actions': 8}}))


class GrowthTest(unittest.TestCase):
    def test_marker_cannot_mask_missing_payload_or_wrong_direction(self):
        self.assertEqual(missing_dma({0: 'MM2S', 2: 'S2MM'},
                                     {(0, 'S2MM'): 12, (4, 'S2MM'): 128},
                                     {'aiex.dma_await_task': 8}),
                         ['port 0 missing MM2S', 'port 2 missing S2MM'])

    def test_encoded_byte_growth_is_distinct_from_ir_command_growth(self):
        sample = {'actions': 1, 'operations': {'bd': 2}, 'shim_commands': {'S2MM_bds': 1}}
        self.assertEqual(growth(dict(sample, instruction_bytes=20), dict(sample, instruction_bytes=36)),
                         {'instruction_bytes': 16})
        self.assertEqual(growth(dict(sample, instruction_bytes=None), dict(sample, instruction_bytes=36)), {})

    def test_one_command_type_cannot_hide_growth_in_another(self):
        def counts(actions, bd, start, ingress):
            return {'actions': actions, 'operations': {'bd': bd, 'start': start},
                    'shim_commands': {'MM2S_starts': ingress}}

        self.assertEqual(growth(counts(1, 3, 5, 1), counts(2, 5, 3, 2)),
                         {'actions': 1, 'operations/bd': 2, 'shim_commands/MM2S_starts': 1})


if __name__ == '__main__':
    unittest.main()
