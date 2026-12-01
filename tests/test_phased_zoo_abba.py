import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_phased_zoo_abba import ARMS, ZOO, preflight_references, receipt, workloads
from zoo_fixture import vgg_fixture_identity


def fixture_log(total):
    return ''.join(f'STYLE_BEGIN {n}\nlazy dispatch npu_chain.fwd 7.0 ms words 14: conv\n'
                   f'STYLE_END {n} 0.01 1.0 0.002\n' for n in range(1, total+1))


class TestPhasedZooAbba(unittest.TestCase):
    def test_only_the_five_zoo_models_are_timed(self):
        config = dict(models=dict.fromkeys((*ZOO, 'tiny_k4', 'wide_stride2_72')),
                      unmatched_baseline={'wide_stride2_72': 'not supported in old build'})
        for phase in ARMS:
            self.assertEqual(workloads(config, phase), ZOO)
            self.assertEqual(workloads(config, phase, 'unet'), ('unet',))
        self.assertEqual(workloads(config, 'warm-A'), (*ZOO, 'tiny_k4'))
        self.assertEqual(workloads(config, 'warm-B'), (*ZOO, 'tiny_k4', 'wide_stride2_72'))

    def test_warm_compile_is_separate_and_first_step_is_never_timed(self):
        warm, _ = receipt(fixture_log(7), dict(exit_status=0, compiler_active_s=10, fixture_elapsed_s=12),
                          cache_only=False, steady=(), total=7)
        self.assertEqual(warm, dict(fixture_elapsed_s=12, compile_s=10, warmup_and_checks_s=2, timed_s=0))
        timing, rows = receipt(fixture_log(17), dict(exit_status=0, compiler_active_s=0, fixture_elapsed_s=1),
                               cache_only=True, steady=range(6, 18), total=17)
        self.assertEqual(len(rows), 17)
        self.assertAlmostEqual(timing['timed_s'], .12)
        self.assertAlmostEqual(timing['warmup_and_checks_s'], .88)
        self.assertEqual(timing['compile_s'], 0)

    def test_compiler_in_step_one_invalidates_timing_even_if_not_sampled(self):
        before_step_one = 'torch-xdna2: compiling 1 NPU kernel programs (first run after an install)\n'
        with self.assertRaisesRegex(ValueError, 'compiler'):
            receipt(before_step_one + fixture_log(17), dict(exit_status=0, compiler_active_s=0, fixture_elapsed_s=1),
                    cache_only=True, steady=range(6, 18), total=17)
        with self.assertRaisesRegex(ValueError, 'compiler'):
            receipt(fixture_log(17), dict(exit_status=0, compiler_active_s=.01, fixture_elapsed_s=1),
                    cache_only=True, steady=range(6, 18), total=17)

    def test_short_reference_fails_before_a_full_gate_but_can_warm(self):
        with TemporaryDirectory() as temporary:
            refs = Path(temporary)
            for backend in ('cpu_bf16', 'cpu_fp32'):
                root = refs / backend
                for s in (1, 4):
                    checkpoint = root / f'step-{s}'
                    checkpoint.mkdir(parents=True)
                    (checkpoint/'index.json').write_text('[]')
                (root/'fixture.json').write_text(json.dumps(vgg_fixture_identity()))
                (root/'losses.json').write_text(json.dumps({s: 1. for s in range(1, 9)}))
            config = {'models': {'vgg11_128': {'directory': str(refs), 'check_step': 4}}}
            preflight_references(config, ('warm-B',), 5, 'vgg11_128')
            with self.assertRaisesRegex(ValueError, 'through step 17'):
                preflight_references(config, ('warm-B', *ARMS), 5, 'vgg11_128')

    def test_missing_steady_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            receipt(fixture_log(16), dict(exit_status=0, compiler_active_s=0, fixture_elapsed_s=1),
                    cache_only=True, steady=range(6, 18), total=17)


if __name__ == '__main__':
    unittest.main()
