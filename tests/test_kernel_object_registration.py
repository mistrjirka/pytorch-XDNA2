"""Verify AIE IR and per-core object lists without compiling an image."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path.insert(0, str(DESIGNS))


class KernelObjectRegistrationTest(unittest.TestCase):
    def test_optimization_level_required_at_every_declaration(self):
        from kernel_declarations import KernelSpec
        for flags in ((), ('-DTEST',), ('-O2','-Oz')):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, 'exactly one'):
                KernelSpec('probe',(),flags)
        for level in ('-O2','-Oz'):
            self.assertEqual(KernelSpec('probe',(),(level,)).flags,(level,))
        from window_kernels import window_kernel_specs, dense_kernel_specs
        specs = {spec.symbol: spec for spec in (*window_kernel_specs(), *dense_kernel_specs())}
        for symbol, level in (('coef_chunk','-Oz'), ('matmul_window','-O2'), ('dense_window_mac','-O2')):
            self.assertEqual([flag for flag in specs[symbol].flags if flag.startswith('-O')], [level])
    def test_same_path_source_changes_get_distinct_object_paths(self):
        from kernel_declarations import KernelSpec, declare_kernels
        specs=(KernelSpec('registration_revision_a',(),('-Oz',)),
               KernelSpec('registration_revision_b',(),('-Oz',)))
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'object_registration_probe.cc'
            src.write_text('// revision 1\n')
            first=declare_kernels(src,{}, {},specs)
            src.write_text('// revision 2\n')
            revised=declare_kernels(src,{}, {},specs)
            first_name,={k.object_file_name for k in first.values()}
            revised_name,={k.object_file_name for k in revised.values()}
            self.assertNotEqual(first_name,revised_name)

    def test_float_loss_object_exports_match_fragment_ownership(self):
        from unittest.mock import patch
        from float_loss import float_loss_engine, float_mean_engine, float_reduce_engine

        def exports(engine):
            # Use the real engine factory's compiler flags to build the
            # actual translation unit and inspect its defined C exports.
            with patch('kernel_declarations.declare_kernels') as declare:
                declare.return_value = {}
                engine.prepare()
            call = declare.call_args
            source, _, _, specs = call.args
            flags = {tuple((call.kwargs['extra_flags'] or {}).get(spec.symbol, ())) for spec in specs}
            extra, = flags
            with tempfile.TemporaryDirectory() as tmp:
                obj = Path(tmp) / 'float_loss.o'
                subprocess.run(['c++', '-std=c++20', '-Oz', *extra, '-c', str(source), '-o', str(obj)], check=True)
                symbols = subprocess.check_output(['nm', '-g', '--defined-only', str(obj)], text=True)
            return {line.split()[-1] for line in symbols.splitlines() if ' T ' in line}, {spec.symbol for spec in specs}

        frame, declared_frame = exports(float_loss_engine(('frame',)))
        row_fragments = ('add', 'threshold', 'bias', 'legacy_widen')
        row_exports = set()
        for fragment in row_fragments:
            actual, declared = exports(float_loss_engine((fragment,)))
            self.assertEqual(actual, declared)
            self.assertFalse(row_exports & actual)
            row_exports.update(actual)
        full, declared_full = exports(float_loss_engine(('frame', *row_fragments)))
        mean, declared_mean = exports(float_mean_engine())
        reduce, declared_reduce = exports(float_reduce_engine(('float',)))
        self.assertEqual(frame, declared_frame)
        self.assertEqual(mean, declared_mean)
        self.assertEqual(reduce, declared_reduce)
        maps, declared_maps = exports(float_reduce_engine(('map',)))
        self.assertEqual(maps, declared_maps)
        self.assertFalse(maps & reduce)
        self.assertEqual(full, frame | row_exports)
        self.assertEqual(declared_full, full)
        self.assertFalse(full & (mean | reduce))
        self.assertFalse(mean & reduce)

    def test_shared_source_variants_link_once_without_hiding_symbols(self):
        import aie
        from aie.dialects.aie import AIEDevice, device
        from aie.extras.context import mlir_mod_ctx
        from shared_engines import dw_engine, float_bn_engine, float_ce_engine, float_loss_engine, float_reduce_engine, optimizer_engine
        from shared_engines import float_ce_log_engine, float_ce_nll_engine, float_mean_engine, adaptive_pool_engine, adaptive_sweep_engine
        from shared_program import emit_program, place_program

        cases = (
            (dw_engine, 'conv3x3w_dw_kernel', {'dw_window', 'dw_map_window', 'dw_zero_conv_bias',
                'dw_add_conv_bias', 'dw_emit_conv_bias', 'dw_narrow_map', 'dw_add_map_bias', 'dw_narrow_map_bias'},
             {'zero_dw_f32'}),
            (dw_engine, 'dw_logical_project_kernel', {'dw_project_dense_slab', 'dw_project_compact_slab'}, set()),
            (lambda: float_loss_engine(('frame', 'add', 'threshold', 'bias', 'legacy_widen')),
             'float_loss_kernel', {'float_loss_frame_kernel', 'bf16_add_stream_frame',
                'bf16_threshold_backward_stream_frame', 'bf16_adam_widen_stream_frame', 'bf16_column_sum_begin',
                'bf16_column_sum_step', 'bf16_column_sum_nchw_step', 'bf16_column_sum_nchw_combine',
                'bf16_column_sum_finish', 'bf16_column_sum_drain'}, set()),
            (float_mean_engine, 'float_loss_kernel', {'float_mean_stream_begin', 'float_mean_stream_accumulate'}, set()),
            (adaptive_pool_engine, 'adaptive_pool_kernel', {'adaptive_pool_frame'}, set()),
            (adaptive_sweep_engine, 'adaptive_pool_kernel', {'adaptive_sweep_'+op for op in ('init','begin','end','pull','push')}, set()),
            (float_reduce_engine, 'float_loss_kernel', {'loss_reduce_begin', 'loss_reduce_step',
                'loss_reduce_finish', 'loss_reduce_blocked', 'loss_map_frame'}, set()),
            (float_ce_engine, 'float_ce_kernel', {'float_ce_frame_kernel'}, set()),
            (float_ce_log_engine, 'float_ce_kernel', {'float_ce_log_rows', 'float_ce_sweep_begin',
                'float_ce_sweep_step', 'float_ce_sweep_finish', 'float_ce_sweep_subtract'}, set()),
            (float_ce_nll_engine, 'float_ce_kernel', {'float_ce_nll_reset', 'float_ce_nll_rows_step', 'float_ce_nll_end',
                *('float_ce_nll_index_'+op for op in ('weight','merge','label','logit','sort','finish','status','error','scatter'))}, set()),
            (float_bn_engine, 'float_bn_kernel', {'float_bn_frame_kernel', 'float_bn_tracked_kernel'}, set()),
            (optimizer_engine, 'adam_kernel', {'adam_chunk'}, {'adam_params', 'pack_half'}),
        )
        opt = Path(aie.__file__).resolve().parents[2] / 'bin/aie-opt'
        for factory, stem, shared, separate in cases:
            with self.subTest(engine=factory.__name__), mlir_mod_ctx() as ctx:
                @device(AIEDevice.npu2)
                def array():
                    emit_program(place_program((factory(),)))

                self.assertTrue(ctx.module.operation.verify())
                ir = str(ctx.module)
                declarations = dict(re.findall(r'func.func private @(\w+)[^\n]*link_with = "([^"]+)"', ir))
                self.assertEqual({s for s, obj in declarations.items() if obj.startswith(stem + '-')}, shared | separate)
                common, = {declarations[s] for s in shared}
                variants = {declarations[s] for s in separate}
                self.assertEqual(len(variants), len(separate))
                self.assertNotIn(common, variants)
                linked = subprocess.run([str(opt), '--aie-assign-core-link-files'], input=ir,
                                        text=True, capture_output=True, check=True).stdout
                lists = [re.findall(r'"([^"]+)"', line) for line in re.findall(r'\blink_files = \[([^\]]*)\]', linked)]
                self.assertTrue(any(common in entries for entries in lists))
                self.assertTrue(all(len(entries) == len(set(entries)) for entries in lists))
                if separate == {'zero_dw_f32'}:
                    other, = variants
                    self.assertTrue(any({common, other} <= set(entries) for entries in lists))


if __name__ == '__main__':
    unittest.main()
