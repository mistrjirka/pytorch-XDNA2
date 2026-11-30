"""Dependency and resource-contract checks without IRON or NPU hardware."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from engine_catalogue import ProgramSelection, select_window_program, window_stream_requirements, WINDOW_STREAM_FIELDS
from program_resources import collect_code_resources, data_placement, parse_allocated_sections, stack_use, observe_stack, ResourceOverflow


def elf_report(file, sections):
    return {"FileSummary": {"File": str(file), "Format": "elf32-aie", "Arch": "aie2p"},
            "Sections": [{"Section": {"Name": {"Name": name}, "Address": address, "Size": size,
                                      "Flags": {"Value": flags}}} for name, address, size, flags in sections],
            "Symbols": [{"Symbol": {"Name": {"Name": "main"}}}]}


class EngineCatalogueTest(unittest.TestCase):
    def test_stream_modes_include_layout_preruns_and_only_live_attachments(self):
        fields = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
        for flag, engine in (("merge", "copy"), ("split", "copy"), ("fold", "copy"), ("unfold", "copy"),
                             ("coef", "coef"), ("phase", "phase"), ("pool", "pool"), ("add", "sum"),
                             ("mat", "materialize"), ("maxp", "max")):
            with self.subTest(flag=flag):
                self.assertEqual(window_stream_requirements(dict(fields, **{flag: 1})), (engine, ()))
        self.assertEqual(window_stream_requirements(dict(fields, prologue=2, stats=1, epilogue=128)),
                         ("conv", ("prologue", "stats", "epilogue")))
        # Export streams require the image to compile each unary operation
        # their packets may request.
        self.assertEqual(window_stream_requirements(dict(fields, mat=1, tanh=1, clamp=1)),
                         ("materialize", ("tanh", "clamp")))
        # A copy run does not carry conv code even if another mode flag is set.
        self.assertEqual(window_stream_requirements(dict(fields, split=16, coef=2)), ("copy", ()))
        for bad in ({}, {**fields, "foreign": 1}, dict(fields, phase=-1), dict(fields, phase="16")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                window_stream_requirements(bad)

    def test_window_schedule_supplies_every_selected_image_field(self):
        # Read the real producer without importing its compiler dependencies.
        source = Path(__file__).resolve().parents[1] / 'xdna_train/_designs/conv3x3w.py'
        schedule = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'stream_schedule')
        call, = (node for node in ast.walk(schedule) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == 'window_stream_requirements')
        keys = [ast.literal_eval(key) for key in call.args[0].keys]
        self.assertCountEqual(keys, WINDOW_STREAM_FIELDS)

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

    def test_sum_statistics_are_their_own_fragment(self):
        # A mean's sum statistics (reduce) must not grow images that only
        # hold conv statistics beside sums.
        selection = select_window_program("conv+sum", "prologue+stats+reduce")
        selection.require("sum", ("reduce",))
        selection.require("conv", ("stats",))
        with self.assertRaises(ValueError):
            selection.require("conv", ("reduce",))

    def test_engine_body_is_selected_without_a_matmul_dependency(self):
        selection = select_window_program("coef", "none")
        self.assertEqual(selection.kernels, {"coef_chunk"})
        self.assertEqual(selection.bodies, {"coef"})
        self.assertEqual(select_window_program("copy", "none").kernels, set())

    def test_incompatible_attachment_is_rejected(self):
        for engines, fragments in (("sum", "stats"), ("copy", "prologue"), ("max", "epilogue"), ("conv", "reduce")):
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
            elf.with_suffix(".ld.script").write_text(SCRIPT)
            (project / "aie.mlir").write_text("fixture")
            report = elf_report(elf, [(".text", 0, 100, 6), (".init", 16380, 16, 6)])
            with patch("program_resources.subprocess.run") as run:
                run.side_effect = [Mock(stdout=json.dumps([report])), Mock(stdout=LISTING), Mock(stdout="v")]
                with self.assertRaisesRegex(ResourceOverflow, "linked code exceeds") as error:
                    collect_code_resources(project, "readelf")
                self.assertEqual(error.exception.conflict.resource, "code")
                self.assertEqual(error.exception.conflict.required, 16396)

    def test_no_linked_elf_is_not_a_verified_program(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            collect_code_resources(tmp, "readelf")

    def test_report_does_not_claim_data_path_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            elf = project / "main_core_0_2.elf"
            elf.write_bytes(b"fixture")
            (project / "aie.mlir").write_text("fixture")
            elf.with_suffix(".ld.script").write_text(SCRIPT)
            report = elf_report(elf, [(".text", 0, 100, 6)])
            with patch("program_resources.subprocess.run") as run:
                run.side_effect = [Mock(stdout=json.dumps([report])), Mock(stdout=LISTING), Mock(stdout="v")]
                resources = collect_code_resources(project, "readelf")
            self.assertTrue(resources["code_verified"])
            self.assertFalse(resources["data_path_verified"])
            core = resources["cores"][0]
            self.assertEqual(core["code_end"], 100)
            self.assertEqual(core["stack"]["worst_case"], 64 + 320)
            self.assertEqual(core["data"]["end"], 0x2040 + 0x100)


# Shapes of the pinned llvm-objdump output: local labels belong to the
# function before them, `paddxm [sp], #N` allocates a frame.
LISTING = """
00000000 <__start>:
       0:      \tjl\t#0x20
00000020 <main>:
      20:      \tpaddxm\t [sp], #0x40
      26:      \tjl\t#0x60
00000040 <.LBB0_1>:
      40:      \tjl\t#0x80
      44:      \tmov\tp0, sp
      48:      \tj\t#0x40
00000060 <small>:
      60:      \tpaddxm\t [sp], #0x20
      64:      \tret\tlr
00000080 <large>:
      80:      \tpaddxm\t [sp], #0x140
      84:      \tpaddxm\t [sp], #-0x140
"""
SCRIPT = """MEMORY { data (!RX) : ORIGIN = 0x7F000, LENGTH = 0x100 }
SECTIONS { .data : { *(.data*) } > data }
. = 0x70000;
_sp_start_value_DM_stack = .;
. += 0x400; /* stack */
. = 0x40000;
. += 0x10000;
. = 0x72040;
arena = .;
. += 0x100;
"""


class StackAndDataTest(unittest.TestCase):
    def test_worst_case_stack_follows_the_deepest_call_chain(self):
        observed = observe_stack(LISTING, 64)
        self.assertGreater(observed.worst_case, observed.reserved)
        use = stack_use(LISTING, 1024)
        self.assertEqual(use.worst_case, 64 + 320)
        self.assertEqual(use.deepest_path, ("__start", "main", "large"))

    def test_unbounded_stack_is_not_measured_as_small(self):
        cases = {"indirect call": "\tjl\tp1", "stack-pointer change": "\tmov\tsp, r3"}
        for reason, text in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                stack_use(LISTING + f"      88:      {text}\n", 1024)
        with self.assertRaisesRegex(ValueError, "recursive"):
            stack_use(LISTING + "      88:      \tjl\t#0x20\n", 1024)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            stack_use(LISTING, 256)

    def test_data_placement_covers_buffers_stack_and_linked_data(self):
        placement = data_placement(SCRIPT, [])
        self.assertEqual(placement.regions, {"stack": [0, 0x400], "arena": [0x2040, 0x100]})
        with self.assertRaisesRegex(ValueError, "overlap"):
            data_placement(SCRIPT.replace("0x72040", "0x70200"), [])
        with self.assertRaisesRegex(ValueError, "past"):
            data_placement(SCRIPT.replace(". += 0x100;", ". += 0xE000;"), [])


if __name__ == "__main__":
    unittest.main()
