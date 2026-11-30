"""Verify static image overflow publication without a real AIE compiler."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
import shared_program as shared
from engine_catalogue import select_window_program
from program_catalogue import MaxPoolStripeRequest, ProgramRequest, WindowRequest
from program_outcome import _read_program_candidate
from program_resources import ResourceOverflow
from stage_storage import FrameStorage, StageStorage, StorageType

SOURCE = '0123456789abcdef'


def engine(name, frame_bytes, persistent):
    def layout(n):
        return StageStorage(name, (FrameStorage('test', (n,), StorageType.BYTE),), 64)
    return shared.ImageEngine(name, 'test', layout(frame_bytes), layout(64), persistent, 1, 1, Mock())


class StaticProgramConflictTest(unittest.TestCase):
    def test_union_publishes_replayable_conflict_and_single_engine_does_not(self):
        modules = {n: ModuleType(n) for n in ('aie', 'aie.utils', 'aie.utils.config', 'aie.dialects',
                   'aie.dialects.aie', 'aie.dialects.aiex', 'aie.extras', 'aie.extras.context',
                   'aie.utils.compile', 'aie.utils.compile.utils', 'xdna_tools.kernel_object_cache')}
        def fake(module, **attrs):
            vars(modules[module]).update(attrs)
        no_compile = Mock(side_effect=AssertionError('static proof must not call the compiler'))
        fake('aie.utils.config', peano_install_dir=lambda: '/unused')
        fake('aie.dialects.aie', AIEDevice=None, device=None)
        fake('aie.dialects.aiex', runtime_sequence=None)
        fake('aie.extras.context', mlir_mod_ctx=None)
        fake('aie.utils.compile.utils', compile_external_kernel=no_compile, compile_mlir_module=no_compile)
        fake('xdna_tools.kernel_object_cache', managed_kernel_cache=lambda *_: None)
        req = ProgramRequest((WindowRequest(select_window_program('conv', 'epilogue')), MaxPoolStripeRequest()))
        window, stripe = engine('window', 65280, 64), engine('max_pool_stripe', 512, 256)
        stream = shared.ProgramStream('test', (None,)*5, Mock())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), patch.object(shared, 'program_source_identity', return_value=SOURCE):
            cache = Path(tmp)
            location = cache/SOURCE/req.identity
            for _ in range(2):
                with self.assertRaises(ResourceOverflow) as failed:
                    shared._build_program(location, (window, stripe), stream, contract=req.stream_contract)
                self.assertEqual(failed.exception.conflict.resource, 'core_data')
            report = location/'program.conflict.json'
            proof = json.loads(report.read_text())
            self.assertRegex(proof['proposal_identity'], r'^[0-9a-f]{16}$')
            self.assertEqual(proof['conflict']['evidence']['static_placement'], proof['proposal_identity'])
            candidate, _ = _read_program_candidate(cache, SOURCE, req.to_dict())
            self.assertEqual(candidate['outcome'], dict(status='conflict', resource='core_data', required=65600, capacity=65536))
            self.assertFalse((location/'program.xclbin').exists())
            with self.assertRaisesRegex(ValueError, 'standalone engine max_pool_stripe storage exceeds capacity'):
                shared._build_program(cache/'single', (engine('max_pool_stripe', 65536, 64),), stream)
            self.assertFalse((cache/'single'/'program.conflict.json').exists())
            with self.assertRaisesRegex(ValueError, 'standalone engine max_pool_stripe storage exceeds capacity'):
                shared._build_program(cache/'bad-union', (window,engine('max_pool_stripe',65536,64)), stream)
            self.assertFalse((cache/'bad-union'/'program.conflict.json').exists())
        no_compile.assert_not_called()
