"""Check generic rebudgeting and publication with real MLIR, no hardware."""
from pathlib import Path
from dataclasses import replace
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "xdna_train/_designs")]
from program_resources import CoreResources, DataPlacement, ResourceFacts, ResourceOverflow, StackUse
from shared_program import ImageEngine, PreparedEngine, build_program_image, build_program_stream
from stage_storage import FrameStorage, StageStorage, StorageType as T


def engine():
    storage = lambda stack: StageStorage("test", (FrameStorage("out", (16,), T.BYTE),), stack)
    return ImageEngine("test", "test", storage(512), storage(0), 64, 1, 1,
                       lambda: PreparedEngine((), lambda *args: lambda: None))


def observations(project, readelf, code=32):
    budget = int(Path(project).name.split(".stack")[1].split(".")[0])
    core = CoreResources(0, 2, code, code, "fixture", (), (), StackUse(budget, 128, ("main",), {"main": 128}),
                         DataPlacement({"stack": [0, budget]}, budget + 128))
    return ResourceFacts(tuple(replace(core, column=c, row=r) for c in range(8) for r in range(2, 6)), "fixture", "fixture")


def compile_fixture(module, *, insts_path, xclbin_path=None, **kwargs):
    Path(insts_path).write_bytes(b"complete stream")
    if xclbin_path:
        Path(xclbin_path).write_bytes(b"test image fixture")


class GenericPublicationTest(unittest.TestCase):
    def build(self, out):
        types = (np.ndarray[(16,), np.dtype[np.uint8]],) * 5
        return build_program_stream(out, (engine(),), types,
                                    lambda program, dma, *args: program.select_engine("test"), "stage")

    def test_request_only_image_publishes_no_stream_and_reuses_final_abi(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture) as lower, \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                image = build_program_image(out, (engine(),))
                self.assertEqual(lower.call_count, 2)
                self.assertTrue((out / "program.xclbin").is_file())
                self.assertEqual(list(out.glob("*.bin")), [])
                again = build_program_image(out, (engine(),))
                self.assertEqual(lower.call_count, 2)
                stream = self.build(out)
                self.assertEqual(lower.call_count, 3)
            self.assertEqual(image.identity, again.identity)
            self.assertEqual(image.identity, stream.identity)
            self.assertEqual([path.name for path in out.glob("*.bin")], ["stage.bin"])

    def test_request_only_failure_does_not_publish_an_image_or_stream(self):
        def fail(module, **options):
            compile_fixture(module, **options)
            raise RuntimeError("ordinary compiler failure")

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=fail), \
                    self.assertRaisesRegex(RuntimeError, "ordinary compiler failure"):
                build_program_image(out, (engine(),))
            self.assertFalse((out / "program.xclbin").exists())
            self.assertFalse((out / "program.conflict.json").exists())
            self.assertEqual(list(out.glob("*.bin")), [])

    def test_compact_window_state_cannot_drop_live_reduction_storage(self):
        from engine_catalogue import ProgramSelection
        from window_stage import declare_window_stage

        for fragment in ("stats", "epilogue"):
            with self.subTest(fragment=fragment), self.assertRaisesRegex(ValueError, "complete sum block"):
                declare_window_stage((fragment,), ProgramSelection(("conv",), (fragment,)), sum_elements=4)

    def test_stack_observation_relinks_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)

            def compile(module, **options):
                self.assertFalse((out / "program.xclbin").exists())
                self.assertFalse((out / "stage.bin").exists())
                compile_fixture(module, **options)

            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile) as lower, \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                layout = self.build(out)
            self.assertEqual(lower.call_count, 2)
            self.assertEqual(layout.core.stack_bytes, 128)
            report = json.loads((out / "program.resources.json").read_text())
            self.assertTrue(report["stack_verified"])
            self.assertEqual(report["static_identity"], layout.identity)
            self.assertEqual((out / "stage.bin").read_bytes(), b"complete stream")

    def test_failed_stream_lowering_preserves_the_ready_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                self.build(out)

            def fail(module, *, insts_path, **kwargs):
                Path(insts_path).write_bytes(b"partial")
                raise RuntimeError("lowering failed")

            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=fail), \
                    self.assertRaisesRegex(RuntimeError, "lowering failed"):
                self.build(out)
            self.assertEqual((out / "stage.bin").read_bytes(), b"complete stream")

    def test_code_overflow_never_publishes_an_image_or_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=lambda *args: observations(*args, code=16385)), \
                    self.assertRaisesRegex(ValueError, "linked code exceeds"):
                self.build(out)
            self.assertFalse((out / "program.xclbin").exists())
            self.assertFalse((out / "stage.bin").exists())

    def test_code_overflow_is_verified_at_the_final_stack_layout(self):
        def facts(project, readelf):
            code = 16385 if ".stack64." in str(project) else 32
            return observations(project, readelf, code=code)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture) as lower, \
                    patch("program_resources.collect_resource_facts", side_effect=facts):
                self.build(out)
            self.assertEqual(lower.call_count, 2)
            self.assertTrue((out / "program.xclbin").exists())
            self.assertFalse((out / "program.conflict.json").exists())

    def test_verified_conflict_is_reused_without_recompilation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=lambda *args: observations(*args, code=16385)), \
                    self.assertRaises(ResourceOverflow):
                self.build(out)
            failure = json.loads((out / "program.conflict.json").read_text())
            self.assertEqual(failure["conflict"]["required"], 16385)
            self.assertEqual(failure["conflict"]["evidence"]["stack_budget"], 128)
            with patch("aie.utils.compile.utils.compile_mlir_module") as lower, self.assertRaises(ResourceOverflow):
                self.build(out)
            lower.assert_not_called()
            failure["source_identity"] = "other source"
            (out / "program.conflict.json").write_text(json.dumps(failure))
            with patch("aie.utils.compile.utils.compile_mlir_module") as lower, self.assertRaisesRegex(ValueError, "cached conflict differs"):
                self.build(out)
            lower.assert_not_called()

    def test_same_variant_cannot_reuse_another_storage_footprints_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=lambda *args: observations(*args, code=16385)), \
                    self.assertRaises(ResourceOverflow):
                self.build(out)
            changed = engine()
            changed = replace(changed, core=StageStorage("test", (FrameStorage("out", (32,), T.BYTE),), 512))
            with patch(__name__ + ".engine", return_value=changed), \
                    patch("aie.utils.compile.utils.compile_mlir_module") as lower, \
                    self.assertRaisesRegex(ValueError, "cached conflict differs") as error:
                self.build(out)
            self.assertNotIsInstance(error.exception, ResourceOverflow)
            lower.assert_not_called()

    def test_measured_stack_can_prove_a_storage_conflict(self):
        big = engine()
        big = replace(big, core=StageStorage("test", (FrameStorage("out", (65408,), T.BYTE),), 512))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch(__name__ + ".engine", return_value=big), \
                    patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture) as lower, \
                    patch("program_resources.collect_resource_facts", side_effect=observations), self.assertRaises(ResourceOverflow):
                self.build(out)
            self.assertEqual(lower.call_count, 1)
            failure = json.loads((out / "program.conflict.json").read_text())
            self.assertEqual(failure["conflict"]["resource"], "core_data")
            self.assertEqual(failure["conflict"]["evidence"]["measured_stack"], 128)
            self.assertFalse((out / "program.xclbin").exists())

    def test_final_data_link_failure_is_cached_but_probe_failure_is_not(self):
        diagnostic = "ld.lld: error: section '.bss' will not fit in region 'data': overflowed by 32 bytes"

        def fail(module, **options):
            work = Path(options["work_dir"])
            if ".stack64." in work.name:
                return compile_fixture(module, **options)
            for column in range(8):
                for row in range(2, 6):
                    (work / f"main_core_{column}_{row}.ld.script").write_text(
                        "MEMORY { data (!RX) : ORIGIN = 0x7FFF0, LENGTH = 0x10 }\n"
                        "SECTIONS { .data : { *(.data*) } > data\n. = 0x70000;\n"
                        "_sp_start_value_DM_stack = .;\n. += 0x80;\n.bss : { *(.bss*) } > data\n}\n")
                    (work / f"main_core_{column}_{row}.o").write_bytes(b"core fixture")
            raise RuntimeError(diagnostic)

        def facts(*args):
            observed = observations(*args)
            return replace(observed, cores=tuple(replace(observed.cores[0], column=c, row=r)
                                                 for c in range(8) for r in range(2, 6)))

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=fail) as lower, \
                    patch("program_resources.collect_resource_facts", side_effect=facts), self.assertRaises(ResourceOverflow):
                self.build(out)
            self.assertEqual(lower.call_count, 2)
            failure = json.loads((out / "program.conflict.json").read_text())
            self.assertEqual(failure["conflict"]["required"], 65568)
            self.assertEqual(failure["conflict"]["evidence"]["stack_budget"], 128)
            self.assertFalse((out / "program.xclbin").exists())
            self.assertFalse((out / "stage.bin").exists())
            with patch("aie.utils.compile.utils.compile_mlir_module") as lower, self.assertRaises(ResourceOverflow):
                self.build(out)
            lower.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=RuntimeError(diagnostic)), \
                    self.assertRaisesRegex(RuntimeError, "overflowed by 32"):
                self.build(out)
            self.assertFalse((out / "program.conflict.json").exists())

    def test_unrelated_compile_failure_is_not_a_resource_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=RuntimeError("compiler failed")), \
                    self.assertRaisesRegex(RuntimeError, "compiler failed"):
                self.build(out)
            self.assertFalse((out / "program.conflict.json").exists())
            self.assertFalse((out / "program.xclbin").exists())

    def test_same_key_lowerings_own_distinct_temporary_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                self.build(out)
            paths, barrier = [], Barrier(2)

            def lower(module, **options):
                paths.append(options["insts_path"])
                barrier.wait(timeout=10)
                compile_fixture(module, **options)

            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=lower), ThreadPoolExecutor(2) as workers:
                futures = [workers.submit(self.build, out) for _ in range(2)]
                for future in futures:
                    future.result(timeout=30)
            self.assertEqual(len(set(paths)), 2)
            self.assertEqual((out / "stage.bin").read_bytes(), b"complete stream")

    def test_mismatched_stream_contract_is_rejected_before_lowering(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                self.build(out)
            path = out / "program.resources.json"
            report = json.loads(path.read_text())
            report["stream_contract"] = {"arguments": 6}
            path.write_text(json.dumps(report))
            with patch("aie.utils.compile.utils.compile_mlir_module") as lower, \
                    self.assertRaisesRegex(ValueError, "stream contract"):
                self.build(out)
            lower.assert_not_called()

    def test_mismatched_static_abi_is_rejected_before_lowering(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("aie.utils.compile.utils.compile_mlir_module", side_effect=compile_fixture), \
                    patch("program_resources.collect_resource_facts", side_effect=observations):
                self.build(out)
            path = out / "program.resources.json"
            report = json.loads(path.read_text())
            report["static_identity"] = "wrong ABI fixture"
            path.write_text(json.dumps(report))
            with patch("aie.utils.compile.utils.compile_mlir_module") as lower, \
                    self.assertRaisesRegex(ValueError, "cached program ABI"):
                self.build(out)
            lower.assert_not_called()


if __name__ == "__main__":
    unittest.main()
