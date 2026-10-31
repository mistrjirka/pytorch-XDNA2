"""Only a measured final-stack data link failure can justify a program split."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from shared_program import verified_link_data_overflow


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
