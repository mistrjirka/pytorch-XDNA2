"""Check compiler selection from real device.py definitions without importing torch."""
import ast
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock,patch
from xdna_tools import toolchain
from xdna_tools.design_sources import design_sources, program_source_identity


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'pkg/xdna_train'
        designs=self.root/'_designs';designs.mkdir(parents=True)
        for source in design_sources(designs,'conv3x3w'): source.write_text('source')
        env=patch.dict(os.environ,{'TORCH_XDNA2_CACHE':str(Path(self.temp.name)/'cache')},clear=True)
        env.start();self.addCleanup(env.stop)
        tree=ast.parse((Path(__file__).resolve().parents[1]/'xdna_train/device.py').read_text())
        names={'_iron_compiler','_iron_command','_configure_iron_family','_configure_program_compiler'}
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        self.state={'__name__':'test_backend.device','__package__':'test_backend','_ROOT':self.root,
                    'Path':Path,'os':os,'sys':sys,'hashlib':hashlib,'_iron_python':Mock(return_value='')}
        fake=types.ModuleType('test_backend._build');fake._cache_root=toolchain.cache_root
        modules=patch.dict(sys.modules,{'test_backend._build':fake});modules.start();self.addCleanup(modules.stop)
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<device-selection>','exec'),self.state)
        self.fn=self.state['_configure_iron_family'];self.configure=Mock()

    def test_program_service_configuration_does_not_install_or_load_a_family(self):
        for source in design_sources(self.root/'_designs','shared_program'):
            if not source.exists():source.parent.mkdir(parents=True,exist_ok=True);source.write_text('source')
        configure=Mock();self.state['_C']=types.SimpleNamespace(configure_program_compiler=configure)
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python') as auto:
            self.state['_configure_program_compiler']()
        auto.assert_not_called()
        self.assertEqual(configure.call_args.args,(str(toolchain.cache_root()/'programs'),
                         program_source_identity(self.root/'_designs'),[]))
        self.configure.assert_not_called()

    def test_empty_explicit_disables_auto(self):
        os.environ['XDNA_IRON_PYTHON']=''
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python') as managed:
            self.fn('conv3x3w',self.configure)
        auto.assert_not_called();managed.assert_not_called();self.configure.assert_not_called()

    def test_explicit_external_precedes_managed(self):
        os.environ['XDNA_IRON_PYTHON']='/custom/python';self.state['_iron_python'].return_value='/custom/python'
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python') as managed:
            self.fn('conv3x3w',self.configure)
        auto.assert_not_called();managed.assert_not_called()
        self.assertIn('/custom/python',self.configure.call_args.args[1]);self.assertNotIn('_run_iron',self.configure.call_args.args[1])

    def test_existing_external_no_download(self):
        self.state['_iron_python'].return_value='/legacy/python'
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python',return_value=None):
            self.fn('conv3x3w',self.configure)
        auto.assert_not_called();self.assertIn('/legacy/python',self.configure.call_args.args[1])

    def test_managed_compiler_wrapper(self):
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python',return_value=Path('/managed dir/env/bin/python')):
            self.fn('conv3x3w',self.configure)
        auto.assert_not_called();cmd=shlex.split(self.configure.call_args.args[1])
        self.assertIn('/managed dir/env/bin/python',cmd);self.assertTrue(any(p.endswith('_run_iron.py') for p in cmd))

    def test_cold_install_automatically(self):
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python',return_value=Path('/managed/env/bin/python')) as auto:
            self.fn('conv3x3w',self.configure)
        auto.assert_called_once();self.configure.assert_called_once()

    def test_failed_setup_keeps_cpu(self):
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python',return_value=None):
            self.fn('conv3x3w',self.configure)
        self.configure.assert_not_called()

    def test_managed_and_external_artifacts_separate(self):
        self.state['_iron_python'].return_value='/legacy/python'
        with patch.object(toolchain,'managed_python',return_value=None):self.fn('conv3x3w',self.configure)
        external=self.configure.call_args.args[0]
        with patch.object(toolchain,'managed_python',return_value=Path('/managed/python')):self.fn('conv3x3w',self.configure)
        self.assertNotEqual(self.configure.call_args.args[0],external)

    def test_extracted_sources_invalidate_the_configured_cache(self):
        os.environ['XDNA_IRON_PYTHON']='/custom/python';self.state['_iron_python'].return_value='/custom/python'
        self.fn('conv3x3w',self.configure)
        original=self.configure.call_args.args[0]
        for source in design_sources(self.root/'_designs','conv3x3w')[2:]:
            before=source.read_bytes()
            source.write_bytes(before+b'\n# changed\n')
            self.fn('conv3x3w',self.configure)
            self.assertNotEqual(original,self.configure.call_args.args[0],source.name)
            source.write_bytes(before)

    def test_missing_extracted_source_does_not_configure_a_partial_program(self):
        sources=design_sources(self.root/'_designs','conv3x3w')
        sources[-1].unlink()
        with patch.object(toolchain,'automatic_python') as auto:
            self.fn('conv3x3w',self.configure)
        auto.assert_not_called();self.configure.assert_not_called()

    def test_shared_cache_binds_private_scratch_and_uses_its_matching_builder(self):
        cache=Path(self.temp.name)/'shared';cache.mkdir()
        binding={"argument":4,"region_bytes":1<<28,"bytes":128}
        (cache/'conv3x3w.resources.json').write_text(json.dumps({"stream_contract":{"completion":binding}}))
        for source in design_sources(self.root/'_designs','window_shared'):
            if not source.exists():source.parent.mkdir(parents=True,exist_ok=True);source.write_text('source')
        os.environ.update(XDNA_IRON_PYTHON='/custom/python',XDNA_CONV3X3W_DIR=str(cache))
        self.state['_iron_python'].return_value='/custom/python'
        self.fn('conv3x3w',self.configure)
        self.assertEqual(self.configure.call_args.kwargs['scratch_binding'],binding)
        self.assertEqual(Path(shlex.split(self.configure.call_args.args[1])[-1]).name,'window_shared.py')

    def test_malformed_completion_contract_does_not_configure_a_runtime(self):
        cache=Path(self.temp.name)/'bad';cache.mkdir()
        report=cache/'conv3x3w.resources.json'
        os.environ.update(XDNA_IRON_PYTHON='/custom/python',XDNA_CONV3X3W_DIR=str(cache))
        self.state['_iron_python'].return_value='/custom/python'
        for content in ('{', '[]', '{"stream_contract":{"completion":{}}}'):
            report.write_text(content)
            with self.subTest(content=content),self.assertRaisesRegex(RuntimeError,'stream contract'):
                self.fn('conv3x3w',self.configure)
        self.configure.assert_not_called()

    def test_cached_program_without_compiler(self):
        cache=Path(self.temp.name)/'artifact';cache.mkdir();(cache/'conv3x3w.xclbin').write_bytes(b'x')
        os.environ.update(XDNA_IRON_PYTHON='',XDNA_CONV3X3W_DIR=str(cache))
        self.fn('conv3x3w',self.configure)
        self.assertEqual(self.configure.call_args.args[1],'')


if __name__=='__main__':unittest.main()
