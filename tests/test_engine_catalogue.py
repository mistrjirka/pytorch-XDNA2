"""Dependency and resource-contract checks without IRON or NPU hardware."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from engine_catalogue import ProgramSelection, select_window_program
from program_resources import collect_code_resources, parse_allocated_sections


def elf_report(file, sections):
    return {"FileSummary": {"File": str(file), "Format": "elf32-aie", "Arch": "aie2p"},
            "Sections": [{"Section": {"Name": {"Name": name}, "Address": address, "Size": size,
                                      "Flags": {"Value": flags}}} for name, address, size, flags in sections],
            "Symbols": [{"Symbol": {"Name": {"Name": "main"}}}]}


class EngineCatalogueTest(unittest.TestCase):
    def test_sum_has_no_conv_code(self):
        selection = select_window_program("sum", "base")
        self.assertEqual(selection.kernels, {"materialize_half"})
        self.assertNotIn("matmul_window", selection.kernels)
        selection.require("sum")
        with self.assertRaises(ValueError):
            selection.require("conv")

    def test_shared_fragment_helpers_are_deduplicated(self):
        selection = select_window_program("conv+sum", "prologue+stats+epilogue")
        self.assertEqual(len([s for s in selection.kernels if s == "epilogue_emit"]), 1)
        selection.require("sum", ("prologue",))
        selection.require("conv", ("stats",))
        selection.require("conv", ("epilogue",))
        with self.assertRaises(ValueError):
            selection.require("sum", ("stats",))

    def test_engine_body_is_selected_without_a_matmul_dependency(self):
        selection = select_window_program("coef", "none")
        self.assertEqual(selection.kernels, {"coef_chunk"})
        self.assertEqual(selection.bodies, {"coef"})
        self.assertEqual(select_window_program("copy", "none").kernels, set())

    def test_incompatible_attachment_is_rejected(self):
        for engines, fragments in (("sum", "stats"), ("copy", "prologue"), ("max", "epilogue")):
            with self.subTest(engines=engines), self.assertRaises(ValueError):
                select_window_program(engines, fragments)

    def test_unknown_duplicate_and_noncanonical_selections_are_rejected(self):
        for names in (("unknown",), ("sum", "sum"), ("sum", "conv")):
            with self.subTest(names=names), self.assertRaises(ValueError):
                ProgramSelection(names, ())
        with self.assertRaises(ValueError):
            ProgramSelection(("conv",), ("unknown",))

    def test_fragment_and_engine_changes_change_program_identity(self):
        plain = select_window_program("conv", "none")
        for selection in (select_window_program("conv+sum", "none"), select_window_program("conv", "prologue")):
            self.assertNotEqual(plain.identity, selection.identity)
        self.assertIsNone(select_window_program("", "base"))


class CodeResourcesTest(unittest.TestCase):
    def test_nonallocated_tables_are_not_npu_memory(self):
        report = elf_report("core.elf", [(".text", 0, 100, 6), (".symtab", 0, 50000, 0), (".data", 500000, 128, 2)])
        sections = parse_allocated_sections(report)
        self.assertEqual([s.name for s in sections], [".text", ".data"])
        self.assertEqual([s.size for s in sections if s.executable], [100])

    def test_invalid_or_unknown_reports_do_not_count_as_zero(self):
        good = elf_report("core.elf", [(".text", 0, 100, 6)])
        bad_arch = copy.deepcopy(good)
        bad_arch["FileSummary"]["Arch"] = "unknown"
        for report in ({}, bad_arch, elf_report("core.elf", []),
                       elf_report("core.elf", [(".text", 0, 100, 6), (".init", 50, 10, 6)]),
                       elf_report("core.elf", [(".text", 0, -1, 6)])):
            with self.subTest(report=report), self.assertRaises(ValueError):
                parse_allocated_sections(report)

    def test_executable_gaps_cannot_hide_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            elf = project / "main_core_0_2.elf"
            elf.write_bytes(b"fixture")
            report = elf_report(elf, [(".text", 0, 100, 6), (".init", 16380, 16, 6)])
            with patch("program_resources.subprocess.run") as run:
                run.return_value.stdout = json.dumps([report])
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    collect_code_resources(project, "readelf")

    def test_no_linked_elf_is_not_a_verified_program(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            collect_code_resources(tmp, "readelf")

    def test_report_does_not_claim_data_path_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            elf = project / "main_core_0_2.elf"
            elf.write_bytes(b"fixture")
            (project / "aie.mlir").write_text("fixture")
            report = elf_report(elf, [(".text", 0, 100, 6)])
            with patch("program_resources.subprocess.run") as run:
                run.return_value.stdout = json.dumps([report])
                resources = collect_code_resources(project, "readelf")
            self.assertTrue(resources["code_verified"])
            self.assertFalse(resources["data_path_verified"])
            self.assertEqual(resources["cores"][0]["code_end"], 100)


if __name__ == "__main__":
    unittest.main()
