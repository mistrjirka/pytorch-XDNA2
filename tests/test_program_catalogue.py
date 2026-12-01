"""Cold requests must not depend on a compiler, report or existing cache."""
from pathlib import Path
import copy
import json
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from engine_catalogue import ProgramSelection
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest, ResourceConflict, catalogue


class ProgramRequestTest(unittest.TestCase):
    def setUp(self):
        self.conv = WindowRequest(ProgramSelection(("conv",), ()))
        self.request = ProgramRequest((self.conv, DwRequest(), OptimizerRequest()))

    def test_round_trip_and_cold_contract_cover_every_family(self):
        request = ProgramRequest.from_dict(json.loads(json.dumps(self.request.to_dict())))
        self.assertEqual(request, self.request)
        self.assertEqual(request.identity, self.request.identity)
        for family, expected in (("conv3x3w", "window"), ("conv3x3w_dw", "dw"), ("adam", "state")):
            self.assertEqual(request.engine_for(family).name, expected)
        contract = request.stream_contract
        self.assertEqual(contract["arguments"], 5)
        self.assertEqual(contract["completion"], {"argument": 4, "region_bytes": 1 << 28, "bytes": 128})
        contract["completion"]["bytes"] = 1
        self.assertEqual(request.stream_contract["completion"]["bytes"], 128)

    def test_spatial_window_has_a_separate_composable_stage(self):
        from program_catalogue import SpatialWindowRequest
        request = ProgramRequest((self.conv, SpatialWindowRequest()))
        self.assertEqual(ProgramRequest.from_dict(request.to_dict()), request)
        self.assertEqual(request.engine_for('spatial_window').name, 'spatial_window')
        self.assertEqual(request.engine_for('conv3x3w'), self.conv)
        self.assertNotEqual(request.identity, ProgramRequest((self.conv,)).identity)

    def test_float_sigmoid_family_has_own_key_and_stream(self):
        from program_catalogue import FloatSigmoidRequest, FloatElementwiseRequest
        from float_loss import FloatSigmoid, FloatElementwise
        from program_streams import create_program_stream
        self.assertEqual(FloatSigmoid(2048).key, 'float_sigmoid_n2048')
        self.assertEqual(FloatElementwise(2048).key, 'float_elementwise_n2048')
        request = ProgramRequest((FloatSigmoidRequest(),))
        request = ProgramRequest.from_dict(request.to_dict())
        stream = create_program_stream(request, 'float_sigmoid', {'tasks': 2048})
        self.assertEqual(stream.key, 'float_sigmoid_n2048')
        scalar = create_program_stream(
            ProgramRequest.from_dict(ProgramRequest((FloatElementwiseRequest(),)).to_dict()),
            'float_elementwise', {'tasks': 1})
        self.assertEqual(scalar.key, 'float_elementwise_n1')

    def test_folded_float_stream_passes_requested_engine_to_emitter(self):
        from unittest.mock import Mock, patch
        from program_catalogue import CopyRequest, FloatElementwiseRequest, FloatMeanRequest, FloatSigmoidRequest
        from program_streams import create_program_stream

        union = ProgramRequest((CopyRequest(), FloatMeanRequest(), FloatElementwiseRequest(), FloatSigmoidRequest()))
        with patch('float_loss.emit_float_loss') as emit:
            for name, tasks in (('float_sigmoid', 576), ('float_elementwise', 1)):
                stream = create_program_stream(union, name, {'tasks': tasks})
                program = Mock()
                stream.emit(program, None, None, None, None, None, None)
                self.assertEqual(emit.call_args.kwargs, {'engine_name': name})
                self.assertEqual(emit.call_args.args[-1].tasks, tasks)
                self.assertEqual(program.complete_stage.call_args.args[0], name)

    def test_compact_phase_split_has_its_own_bounded_stream(self):
        from compact_phase_split import CompactPhaseSplit
        from program_catalogue import CompactPhaseSplitRequest
        from program_streams import create_program_stream
        from xdna_tools.design_sources import design_sources

        request = ProgramRequest((CompactPhaseSplitRequest(),))
        self.assertEqual(ProgramRequest.from_dict(request.to_dict()), request)
        for batch in (8, 16, 64):
            shape = CompactPhaseSplit(batch, 128, 128)
            stream = create_program_stream(request, 'compact_phase_split', vars(shape))
            self.assertEqual(stream.key, f'compact_phase_split_b{batch}_h128_w128')
            self.assertEqual(shape.visits, 2 * batch)
        for shape in ((128,128,128), (7,128,128), (8,127,128), (8,128,129)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                CompactPhaseSplit(*shape)
        names = {p.name for p in design_sources(Path(__file__).resolve().parents[1] / 'xdna_train/_designs',
                                                'shared_program')}
        self.assertTrue({'compact_phase_split.py', 'compact_phase_split_kernel.cc'} <= names)

    def test_compact_zero_accepts_only_aligned_bounded_dma_extents(self):
        from program_catalogue import HalfwordCopyRequest
        from program_streams import create_program_stream

        request = ProgramRequest((HalfwordCopyRequest(),))
        self.assertEqual(create_program_stream(request, 'halfword_copy', {'halfword_copy': 'z,516'}).key,
                         'halfword_copy_z_516')
        for extent in (0, -4, 6, (1 << 28) + 4):
            with self.assertRaises(ValueError):
                create_program_stream(request, 'halfword_copy', {'halfword_copy': f'z,{extent}'})

    def test_compact_zero_keeps_partial_page_within_queue_limit(self):
        from unittest.mock import patch
        from dma_zero import DMA_ZERO_BYTES, emit_linear_zeros

        # Every column has 900 pages plus one word. The fifth start must
        # not be issued beside four full-page queue starts.
        extent = 8 * (900 * DMA_ZERO_BYTES + 4)
        with patch('dma_zero.emit_zero_waves') as emit:
            emit_linear_zeros(None, None, None, 0, extent)
            waves = list(emit.call_args.args[2])
        self.assertEqual([len(wave) for wave in waves], [8, 8])
        spans = sorted((frame.offset, frame.offset + frame.length)
                       for wave in waves for _, frame, _, _ in wave)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], extent)
        self.assertEqual([e for _, e in spans[:-1]], [s for s, _ in spans[1:]])
        for wave in waves:
            for _, _, _, size in wave:
                full, tail = divmod(size, DMA_ZERO_BYTES)
                self.assertLessEqual((full + 255) // 256 + bool(tail), 4)

    def test_split_float_families_are_separate_declared_engines(self):
        from program_catalogue import FloatLossRequest, FloatElementwiseRequest, FloatSigmoidRequest, FloatBNRequest
        from float_loss import FloatLoss, FloatElementwise, FloatSigmoid, FloatBN
        request = ProgramRequest((FloatLossRequest(), FloatElementwiseRequest(), FloatSigmoidRequest(), FloatBNRequest()))
        self.assertEqual(ProgramRequest.from_dict(request.to_dict()), request)
        for family, spec in (("float_loss", FloatLoss), ("float_elementwise", FloatElementwise),
                             ("float_sigmoid", FloatSigmoid), ("float_bn", FloatBN)):
            self.assertEqual(request.engine_for(family).name, family)
            self.assertEqual(spec(16).key, family + "_n16")
            self.assertEqual(catalogue()["engines"][family]["submission_prefix"], family + ":")

    def test_float_transport_and_reduction_capability_cover_only_their_streams(self):
        from program_catalogue import FloatLossRequest, FloatReduceRequest, FloatMeanRequest
        from program_streams import create_program_stream
        transport, reduce = FloatLossRequest(('frame', 'add', 'threshold', 'bias', 'legacy_widen')), FloatReduceRequest()
        for engine, options in (
            (transport, dict(tasks=1)), (transport, dict(bf16_adam_widen=1024)),
            (transport, dict(bf16_threshold_backward='2x1x2048x2048x2048')), (transport, dict(bf16_add=67)),
            (transport, dict(bf16_column_sum='1x64x1x1x3x9x64x0x0')),
            (FloatMeanRequest(), dict(reduce_mean=257)), (reduce, dict(loss_reduce='257,1,0')),
            (reduce, dict(loss_reduce='257,3,0')),
        ):
            with self.subTest(engine=engine.name, options=options):
                other = reduce if engine is transport else transport
                for request in (ProgramRequest((engine,)), ProgramRequest(tuple(dict.fromkeys((transport, reduce, engine))))):
                    request = ProgramRequest.from_dict(request.to_dict())
                    stream = create_program_stream(request, engine.name, options)
                    self.assertTrue(stream.key.startswith(engine.name + '_'))
                with self.assertRaises(ValueError):
                    create_program_stream(ProgramRequest((other,)), engine.name, options)
                with self.assertRaises(ValueError):
                    create_program_stream(ProgramRequest((other,)), other.name, options)

    def test_retired_dw_compact_is_not_a_production_fragment_or_stream(self):
        from program_catalogue import FloatLossRequest
        from program_streams import create_program_stream
        with self.assertRaisesRegex(ValueError, 'invalid FloatLoss handler fragments'):
            FloatLossRequest(('compact',))
        with self.assertRaisesRegex(ValueError, 'exactly one stream mode'):
            create_program_stream(ProgramRequest((FloatLossRequest(),)),
                                  'float_loss', {'dw_compact': '513x1'})

    def test_adaptive_sweep_needs_no_legacy_frame_handler(self):
        from program_catalogue import AdaptivePoolRequest, AdaptiveSweepRequest
        from program_streams import create_program_stream
        sweep, legacy = AdaptiveSweepRequest(), AdaptivePoolRequest()
        options = dict(sweep='1x1x4x4x7x7x2x1x0x16x4x16x0x28x4x28')
        for modes in ((sweep,), (sweep,legacy)):
            request = ProgramRequest.from_dict(ProgramRequest(modes).to_dict())
            self.assertTrue(create_program_stream(request,sweep.name,options).key.startswith('adaptive_sweep_s'))
        with self.assertRaises(ValueError):
            create_program_stream(ProgramRequest((legacy,)),sweep.name,options)
        with self.assertRaises(ValueError):
            create_program_stream(ProgramRequest((sweep,)),legacy.name,dict(tasks=1))

    def test_ce_variants_match_only_their_required_capability(self):
        from program_catalogue import FloatCERequest, FloatCELogRequest, FloatCENllRequest
        from program_streams import create_program_stream
        legacy, log, nll = FloatCERequest(), FloatCELogRequest(), FloatCENllRequest()
        modes = (legacy, log, nll)
        for engine, options, suffix in (
            (legacy, dict(tasks=1), 'n1'),
            (log, dict(log_softmax_rows='32x100x1'), 'rows32x100x1'),
            (log, dict(log_softmax_sweeps='33x16385x0x1'), 'sweeps33x16385x0x1'),
            (nll, dict(nll_rows='32x100x9x-100'), 'nll32x100x9x-100'),
        ):
            with self.subTest(engine=engine.name, options=options):
                for requested in ((engine,), modes):
                    request = ProgramRequest.from_dict(ProgramRequest(requested).to_dict())
                    stream = create_program_stream(request, engine.name, options)
                    fmt = catalogue()['engines'][engine.name]
                    self.assertEqual(stream.key, fmt['prefix'] + suffix)
                for other in modes:
                    if other is engine:
                        continue
                    with self.assertRaises(ValueError):
                        create_program_stream(ProgramRequest((other,)), engine.name, options)
                    with self.assertRaises(ValueError):
                        create_program_stream(ProgramRequest((other,)), other.name, options)

    def test_selected_row_handlers_are_required_and_change_identity(self):
        from program_catalogue import FloatReduceRequest, FloatLossRequest, FloatCELogRequest, FloatCENllRequest
        from program_streams import create_program_stream
        for factory, fields in (
                (FloatCENllRequest,(('fitted',{'nll_rows':'32x100x9x-100'}),
                                     ('indexed',{'nll_indexed':'2500x12289x5x-100'}))),
                (FloatCELogRequest,(('rows',{'log_softmax_rows':'32x100x1'}),
                                     ('sweeps',{'log_softmax_sweeps':'33x16385x0x1'}))),
                (FloatLossRequest,(('frame',{'tasks':1}),('add',{'bf16_add':8193}))),
                (FloatReduceRequest,tuple((handler,{'loss_reduce':f'8192,{mode},0'}) for handler,mode in
                                           (('bf16',5),('map',12),('float',1),('norm',3),('relu',16))))):
            identities=set()
            for selected,options in fields:
                request=ProgramRequest.from_dict(ProgramRequest((factory((selected,)),)).to_dict())
                identities.add(request.identity)
                self.assertTrue(create_program_stream(request,factory.name,options).key)
                for other,unused in fields:
                    if selected!=other:
                        with self.assertRaisesRegex(ValueError,'lacks handler'):
                            create_program_stream(request,factory.name,unused)
            self.assertEqual(len(identities),len(fields))

    def test_row_handler_unions_and_cold_candidate_capabilities(self):
        # Load the real planner catalogue without executing xdna_train/__init__.py.
        source = r'''
from pathlib import Path
import sys
from types import ModuleType
package = ModuleType('host_catalogue_probe')
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
from host_catalogue_probe.planner_catalogue import merge_program_requests
from host_catalogue_probe._designs.program_catalogue import (
    ProgramRequest, FloatReduceRequest, FloatLossRequest, FloatCELogRequest, FloatCENllRequest, ParameterPackRequest,
)
from host_catalogue_probe._designs.program_outcome import load_program_candidate
from tempfile import TemporaryDirectory

for cls, fragments in (
    (FloatReduceRequest, ('bf16', 'bf16_map', 'blocked', 'blocked_map', 'edge', 'float', 'map', 'relu', 'cast')),
    (ParameterPackRequest, ('bias', 'pack')),
    (FloatLossRequest, ('frame', 'add', 'threshold', 'bias')),
    (FloatCELogRequest, ('rows', 'sweeps')),
    (FloatCENllRequest, ('fitted', 'indexed')),
):
    requests = [ProgramRequest((cls((fragment,)),)).to_dict() for fragment in fragments]
    expected = ProgramRequest((cls(fragments),)).to_dict()
    assert merge_program_requests(requests) == expected
    assert merge_program_requests(requests[::-1] + requests[:1]) == expected
    assert merge_program_requests(requests[:1]) == requests[0]
    with TemporaryDirectory() as cache:
        for value in (requests[0], expected):
            candidate = load_program_candidate(cache, '0' * 16, value)
            selected = value['engines'][0]['fragments']
            assert candidate['capabilities'] == sorted([cls.name] + [f'{cls.name}/fragment/{f}' for f in selected])
            assert candidate['outcome'] == {'status': 'unbuilt'}
            assert candidate['identity'].endswith(ProgramRequest.from_dict(value).identity)
'''
        native_package = Path(__file__).resolve().parents[1] / 'xdna_train'
        subprocess.run([sys.executable, '-c', source, str(native_package)], check=True)

    def test_program_variants_and_dispatch_order_have_separate_caches(self):
        base = self.request.identity
        for engines in ((DwRequest(), self.conv, OptimizerRequest()), (self.conv, DwRequest()),
                        (WindowRequest(ProgramSelection(("conv",), ("stats",))), DwRequest(), OptimizerRequest())):
            with self.subTest(engines=engines):
                self.assertNotEqual(base, ProgramRequest(engines).identity)
        self.assertEqual(catalogue()["engines"]["state"]["family"], "adam")

    def test_missing_engine_is_not_silently_enabled(self):
        request = ProgramRequest((DwRequest(),))
        for family in ("conv3x3w", "adam", "unknown"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "does not include"):
                request.engine_for(family)
        with self.assertRaisesRegex(ValueError, "unique"):
            ProgramRequest((DwRequest(), DwRequest()))

    def test_cached_resource_conflicts_cannot_claim_a_fit_or_an_unknown_resource(self):
        conflict = ResourceConflict("code", 18048, 16384, {"linked_code": "fixture"})
        self.assertEqual(ResourceConflict.from_dict(conflict.to_dict()), conflict)
        for fields in ({"required": 16384}, {"required": True}, {"capacity": 0}, {"resource": "compiler_error"}, {"evidence": {}}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ResourceConflict.from_dict({**conflict.to_dict(), **fields})

    def test_malformed_external_requests_fail_at_the_boundary(self):
        good = self.request.to_dict()
        bad = [[], {}, {**good, "extra": 1}, {**good, "schema": True}, {**good, "target": "npu1"},
               {**good, "profile": "unknown"}, {**good, "engines": []}, {**good, "engines": {}},
               {**good, "engines": [{"engine": "missing"}]},
               {**good, "engines": [{"engine": "dw", "engines": ["conv"]}]}]
        for value in ({"engine": "window", "engines": ["conv"], "fragments": ["bad"]},
                      {"engine": "window", "engines": "conv", "fragments": []},
                      {"engine": "window", "engines": ["sum"], "fragments": ["stats"]}):
            bad.append({**good, "engines": [value]})
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ProgramRequest.from_dict(copy.deepcopy(value))


if __name__ == "__main__":
    unittest.main()
