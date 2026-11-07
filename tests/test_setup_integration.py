"""Check compiler selection from real device.py definitions without importing torch.

The program compiler is the only compiler consumer (plan step 6 removed the
per-family stream caches), so it chooses and, on a cold install, prepares the
IRON toolchain.
"""
import ast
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
        for source in design_sources(designs,'shared_program'):
            if not source.exists():source.parent.mkdir(parents=True,exist_ok=True);source.write_text('source')
        env=patch.dict(os.environ,{'TORCH_XDNA2_CACHE':str(Path(self.temp.name)/'cache')},clear=True)
        env.start();self.addCleanup(env.stop)
        tree=ast.parse((Path(__file__).resolve().parents[1]/'xdna_train/device.py').read_text())
        names={'_iron_compiler','_iron_command','_configure_program_compiler'}
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        self.configure=Mock()
        self.state={'__name__':'test_backend.device','__package__':'test_backend','_ROOT':self.root,
                    'Path':Path,'os':os,'sys':sys,'_iron_python':Mock(return_value=''),
                    '_C':types.SimpleNamespace(configure_program_compiler=self.configure)}
        fake=types.ModuleType('test_backend._build');fake._cache_root=toolchain.cache_root
        modules=patch.dict(sys.modules,{'test_backend._build':fake});modules.start();self.addCleanup(modules.stop)
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<device-selection>','exec'),self.state)
        self.fn=self.state['_configure_program_compiler']

    def command(self):
        return self.configure.call_args.args[2]

    def test_configures_the_program_root_and_source_identity(self):
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python',return_value=None):
            self.fn()
        self.assertEqual(self.configure.call_args.args[:2],(str(toolchain.cache_root()/'programs'),
                         program_source_identity(self.root/'_designs')))

    def test_empty_explicit_disables_auto(self):
        os.environ['XDNA_IRON_PYTHON']=''
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python') as managed:
            self.fn()
        auto.assert_not_called();managed.assert_not_called();self.assertEqual(self.command(),[])

    def test_explicit_external_precedes_managed(self):
        os.environ['XDNA_IRON_PYTHON']='/custom/python';self.state['_iron_python'].return_value='/custom/python'
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python') as managed:
            self.fn()
        auto.assert_not_called();managed.assert_not_called()
        self.assertIn('/custom/python',self.command());self.assertFalse(any(p.endswith('_run_iron.py') for p in self.command()))

    def test_existing_external_no_download(self):
        self.state['_iron_python'].return_value='/legacy/python'
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python',return_value=None):
            self.fn()
        auto.assert_not_called();self.assertIn('/legacy/python',self.command())

    def test_managed_compiler_wrapper(self):
        with patch.object(toolchain,'automatic_python') as auto,patch.object(toolchain,'managed_python',return_value=Path('/managed dir/env/bin/python')):
            self.fn()
        auto.assert_not_called()
        self.assertIn('/managed dir/env/bin/python',self.command());self.assertTrue(any(p.endswith('_run_iron.py') for p in self.command()))

    def test_cold_install_automatically(self):
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python',return_value=Path('/managed/env/bin/python')) as auto:
            self.fn()
        auto.assert_called_once();self.assertIn('/managed/env/bin/python',self.command())

    def test_failed_setup_keeps_cpu(self):
        with patch.object(toolchain,'managed_python',return_value=None),patch.object(toolchain,'automatic_python',return_value=None):
            self.fn()
        self.assertEqual(self.command(),[])


if __name__=='__main__':unittest.main()
