"""A failed probe can measure stack; only the real retry proves link overflow."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from shared_program import (ImageEngine, ProbeCoreStack, ProbeStacks, _expanded_probe_script,
                            can_inspect_failed_build_code, recover_probe_stacks, verified_link_data_overflow)
import shared_program
from stage_storage import FrameStorage, StageStorage, StorageType


SCRIPT = """MEMORY { data (!RX) : ORIGIN = 0x7FC40, LENGTH = 0x3C0 }
SECTIONS { .data : { *(.data*) *(.rodata*) } > data
. = 0x70000;
_sp_start_value_DM_stack = .;
. += 0xBC0;
.bss : { *(.bss*) } > data
}
"""
ERROR = "ld.lld: error: section '.bss' will not fit in region 'data': overflowed by 448 bytes"


def link_inputs(project, script=SCRIPT):
    for column in range(8):
        for row in range(2, 6):
            (project / f"main_core_{column}_{row}.ld.script").write_text(script)
            (project / f"main_core_{column}_{row}.o").write_bytes(b"unlinked core fixture")


class ProgramLinkFailureTest(unittest.TestCase):
    def test_final_link_overflow_has_measured_stack_and_actual_capacity_evidence(self):
        measured = SimpleNamespace(required_stack=3008, link_inputs_sha256="probe", readelf_version="pinned readelf",
                                   cores=[SimpleNamespace(column=c, row=r) for c in range(8) for r in range(2, 6)])
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            link_inputs(project)
            conflict = verified_link_data_overflow(project, RuntimeError(ERROR), measured, 3008)
            self.assertEqual((conflict.resource, conflict.required, conflict.capacity), ("core_data", 65984, 65536))
            self.assertEqual(conflict.evidence["measured_stack"], 3008)
            self.assertTrue(conflict.evidence["required_is_lower_bound"])
            self.assertEqual(len(conflict.evidence["linker_scripts_sha256"]), 32)
            self.assertEqual(len(conflict.evidence["link_objects_sha256"]), 32)
            # Interleaved diagnostics do not associate a byte count with a core.
            other = ERROR.replace("448", "384")
            self.assertEqual(verified_link_data_overflow(project, RuntimeError(ERROR + "\n" + other), measured, 3008).required, 65920)
            interleaved = ("[aiecc] Compilation failed with exit code 1:\n" + ERROR + "\n"
                           "clangclang: : error: error: ld.lld command failed with exit code 1 (use -v to see invocation)"
                           "ld.lld command failed with exit code 1 (use -v to see invocation)\n"
                           "Error: Command failed with exit code Error: Command failed with exit code 11\nCompilation failed\n")
            self.assertIsNotNone(verified_link_data_overflow(project, RuntimeError(interleaved), measured, 3008))
            for error, facts, budget in ((ERROR, None, 3008), (ERROR, measured, 8192),
                                         (ERROR + "\nld.lld: error: undefined symbol: missing", measured, 3008),
                                         ("compiler failed", measured, 3008), (ERROR.replace(".bss", ".text"), measured, 3008)):
                with self.subTest(error=error, budget=budget):
                    self.assertIsNone(verified_link_data_overflow(project, RuntimeError(error), facts, budget))

    def test_probe_recovery_declines_unproven_failures(self):
        probe = SCRIPT.replace('0x7FC40', '0x70040').replace('0x3C0', '0xFFC0').replace('0xBC0', '0x40')
        self.assertEqual(_expanded_probe_script(probe), probe.replace('0xFFC0', '0x1ffc0'))
        for invalid in (SCRIPT, probe + probe, probe.replace('0xFFC0', '0x10000'), probe.replace('.bss', '.text'),
                        probe + '\nlimit = LENGTH(data);', probe + '\nlimit = l(data);'):
            self.assertIsNone(_expanded_probe_script(invalid))
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            link_inputs(project, probe)
            (project / 'aie.mlir').touch()
            for c in range(8):
                for r in range(2, 6):
                    if (c, r) != (0, 2):
                        (project / f'main_core_{c}_{r}.elf').touch()
            with patch('subprocess.run') as run:
                mixed = ERROR + '\nld.lld: error: undefined symbol: missing'
                self.assertIsNone(recover_probe_stacks(project, mixed, project))
                run.assert_not_called()
                run.return_value = SimpleNamespace(stdout='', stderr=ERROR.replace('448', '384'), returncode=1)
                self.assertIsNone(recover_probe_stacks(project, ERROR, project))
            (project / 'main_core_0_3.elf').unlink()
            with patch('subprocess.run') as run:
                self.assertIsNone(recover_probe_stacks(project, ERROR, project))
                run.assert_not_called()

    def test_static_bound_uses_retained_stack_only(self):
        core = StageStorage('test', (FrameStorage('arena', (64896,), StorageType.BYTE, 1),), 64)
        memory = StageStorage('test', (FrameStorage('arena', (64,), StorageType.BYTE, 1),), 64)
        engine = ImageEngine('test', 'test', core, memory, 0, 1, 1, None)
        make = lambda retained: ProbeStacks((ProbeCoreStack(0, 2, retained, False),
                                             ProbeCoreStack(0, 3, 1024, True)), 'artifacts', 'objdump')
        proof = shared_program.retained_probe_static_conflict
        self.assertIsNone(proof((engine,), make(64)))
        conflict = proof((engine,), make(640))
        self.assertEqual((conflict.resource, conflict.required, conflict.capacity), ('core_data', 65600, 65536))
        self.assertEqual(conflict.evidence['measured_stack'], 640)
        self.assertTrue(conflict.evidence['required_is_lower_bound'])

    @unittest.skipUnless(os.environ.get('XDNA_TEST_PROBE_RELINK'), 'requires pinned AIE compiler')
    def test_probe_retry_links_at_real_capacity_and_exports_conflict(self):
        root = Path(__file__).resolve().parents[1]
        request = {'schema': 1, 'target': 'npu2', 'profile': 'broadcast_split_one_hot_v1',
                   'engines': [{'engine': 'window', 'engines': ['conv', 'combine', 'copy'], 'fragments': ['prologue']},
                               {'engine': 'float_reduce', 'fragments': ['relu']}]}
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, str(root / 'xdna_train/_designs/program_streams.py'),
                                  '--out', directory, '--request', json.dumps(request), 'image'], cwd=root,
                                 env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 1, run.stderr)
            out = Path(directory)
            conflict_file, = out.rglob('program.conflict.json')
            conflict = json.loads(conflict_file.read_text())['conflict']
            self.assertEqual(conflict['resource'], 'core_data')
            self.assertGreater(conflict['required'], conflict['capacity'])
            evidence = conflict['evidence']
            self.assertGreater(evidence['stack_budget'], 64)
            self.assertTrue(evidence['required_is_lower_bound'])
            self.assertRegex(evidence['stack_observation_artifacts_sha256'], r'^[0-9a-f]{64}$')
            self.assertTrue(evidence['stack_objdump_version'])
            self.assertIn('ld.lld: error:', evidence['linker_error'])
            self.assertTrue(list(out.rglob('.image.stack64.prj')))
            self.assertTrue(list(out.rglob(f'.image.stack{evidence["stack_budget"]}.prj')))
            self.assertTrue(conflict_file.with_name('program.outcome').is_file())
            self.assertFalse(list(out.rglob('stack-analysis-*')) or list(out.rglob('program.xclbin')))

    @unittest.skipUnless(os.environ.get('XDNA_TEST_PROBE_RELINK'), 'requires pinned AIE compiler')
    def test_probe_retry_exports_static_conflict_from_retained_core(self):
        root = Path(__file__).resolve().parents[1]
        request = {'schema': 1, 'target': 'npu2', 'profile': 'broadcast_split_one_hot_v1', 'engines': [
            {'engine': 'window', 'engines': ['conv', 'combine', 'phase', 'copy'],
             'fragments': ['prologue', 'epilogue', 'sigmoid_backward']},
            *({'engine': name} for name in ('dw', 'state', 'parameter_pack', 'copy', 'halfword_copy')),
            {'engine': 'float_loss', 'fragments': ['add']},
            {'engine': 'float_reduce', 'fragments': ['float', 'relu']}, {'engine': 'float_elementwise'}]}
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, str(root / 'xdna_train/_designs/program_streams.py'),
                                  '--out', directory, '--request', json.dumps(request), 'image'], cwd=root,
                                 env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 1, run.stderr)
            out = Path(directory)
            files = list(out.rglob('program.conflict.json'))
            self.assertEqual(len(files), 1, run.stderr)
            conflict = json.loads(files[0].read_text())['conflict']
            self.assertEqual((conflict['resource'], conflict['required'], conflict['capacity']), ('core_data', 65792, 65536))
            evidence = conflict['evidence']
            self.assertEqual(evidence['stack_budget'], 3136)
            col, row = evidence['retained_probe_core']
            self.assertTrue(list(out.rglob(f'.image.stack64.prj/main_core_{col}_{row}.elf')))
            self.assertTrue(evidence['required_is_lower_bound'])
            self.assertNotIn('linker_error', evidence)
            self.assertTrue(files[0].with_name('program.outcome').is_file())
            self.assertFalse(list(out.rglob('.image.stack3136.prj')) or list(out.rglob('program.xclbin')))

    def test_mixed_link_errors_and_partial_elfs_are_not_resource_facts(self):
        mixed = RuntimeError("ld.lld: error: main_core_0_2.ld.script:107: symbol not found: core_0_2\n" + ERROR)
        measured = SimpleNamespace(required_stack=3008, link_inputs_sha256="probe", readelf_version="pinned readelf",
                                   cores=[SimpleNamespace(column=c, row=r) for c in range(8) for r in range(2, 6)])
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            link_inputs(project)
            # Merely finding some linked outputs does not entitle the failed
            # build to use the ELF-based retry path.
            after_link = RuntimeError("Compilation failed after linking")
            (project / "main_core_0_3.elf").touch()
            self.assertFalse(can_inspect_failed_build_code(project, after_link))
            for c in range(8):
                for r in range(2, 6):
                    (project / f"main_core_{c}_{r}.elf").touch()
            self.assertTrue(can_inspect_failed_build_code(project, after_link))
            self.assertFalse(can_inspect_failed_build_code(project, mixed))
            self.assertIsNone(verified_link_data_overflow(project, mixed, measured, 3008))

    def test_partial_or_foreign_link_inputs_do_not_prove_an_own_memory_overflow(self):
        measured = SimpleNamespace(required_stack=3008, link_inputs_sha256="probe", readelf_version="pinned readelf",
                                   cores=[SimpleNamespace(column=c, row=r) for c in range(8) for r in range(2, 6)])
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            link_inputs(project)
            path = project / "main_core_7_5.ld.script"
            for script in (SCRIPT.replace("0x3C0", "0x400"), SCRIPT.replace("0x7FC40", "0x6FC40"),
                           SCRIPT.replace("0xBC0", "0x2000"), SCRIPT.replace(".bss", ".foreign")):
                path.write_text(script)
                self.assertIsNone(verified_link_data_overflow(project, RuntimeError(ERROR), measured, 3008))
            path.unlink()
            # Cancellation may leave only a subset of final scripts. One real
            # overflow suffices, but the measured probe must cover all cores.
            self.assertIsNotNone(verified_link_data_overflow(project, RuntimeError(ERROR), measured, 3008))
            measured.cores.pop()
            self.assertIsNone(verified_link_data_overflow(project, RuntimeError(ERROR), measured, 3008))
            measured.cores.append(SimpleNamespace(column=7, row=5))
            path.write_text(SCRIPT)
            (project / "main_core_7_5.o").unlink()
            self.assertIsNone(verified_link_data_overflow(project, RuntimeError(ERROR), measured, 3008))


if __name__ == "__main__":
    unittest.main()
