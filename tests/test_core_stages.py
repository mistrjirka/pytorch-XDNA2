"""Stage binding and build-cache contracts without IRON or an NPU."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from core_stages import CoreStage, bind_stage_arguments, compose_core_worker
from kernel_declarations import KernelSpec, unique_kernel_specs
from program_build import _compile_stream, build_stream


class CoreStagesTest(unittest.TestCase):
    def test_stages_reuse_handles_by_identity(self):
        shared, separate = [1], [1]
        stages = (CoreStage("a", (shared, separate), (), lambda *args: None),
                  CoreStage("b", (shared,), (), lambda *args: None))
        args, bindings = bind_stage_arguments(stages)
        self.assertEqual(len(args), 2)
        self.assertIs(args[0], shared)
        self.assertIs(args[1], separate)
        self.assertEqual(bindings, [(0, 1), (0,)])

    def test_duplicate_stage_names_do_not_overwrite_a_binding(self):
        stage = CoreStage("duplicate", (), (), lambda: None)
        with self.assertRaises(ValueError):
            bind_stage_arguments((stage, stage))
        with self.assertRaises(ValueError):
            bind_stage_arguments(())

    def test_parameters_are_captured_before_releasing_the_barrier(self):
        events = []

        class Params:
            values = [2, 3, 1]

            def __getitem__(self, index):
                events.append(("read", index))
                return self.values[index]

        class Barrier:
            def wait_for_value(self, value):
                events.append(("wait", value))

            def release_with_value(self, value):
                events.append(("release", value))
                params.values = [99, 99, 0]

        class Worker:
            def __init__(self, fn, args, **kwargs):
                self.fn, self.args = fn, args

        params, barrier = Params(), Barrier()
        stages = (CoreStage("a", (), (0,), lambda n: events.append(("a", n)), enable_index=2),
                  CoreStage("b", (), (1,), lambda n: events.append(("b", n)), enable_index=2))
        iron = types.ModuleType("aie.iron")
        iron.Worker = Worker
        control = types.ModuleType("aie.iron.controlflow")
        control.range_ = range
        device = types.ModuleType("aie.iron.device")
        device.Tile = lambda *position: position
        with patch.dict(sys.modules, {"aie": types.ModuleType("aie"), "aie.iron": iron,
                                      "aie.iron.controlflow": control, "aie.iron.device": device}):
            worker = compose_core_worker(stages, params, barrier, tile=(0, 2), stack_size=1024)
            worker.fn(*worker.args)
        self.assertEqual(events[-2:], [("a", 2), ("b", 3)])
        self.assertFalse(any(kind == "read" for kind, _ in events[events.index(("release", 1)) + 1:]))

    def test_conflicting_kernel_declarations_are_rejected(self):
        a = KernelSpec("shared", ("a",), ("-DMODE=1",))
        b = KernelSpec("shared", ("a",), ("-DMODE=2",))
        same_definition = KernelSpec("shared", ("a",), ("-DMODE=1",))
        self.assertEqual(unique_kernel_specs((a, same_definition)), (a,))
        with self.assertRaises(ValueError):
            unique_kernel_specs((a, b))


class FakeDesign:
    def __init__(self, key):
        self.key, self.compiles = key, 0

    def compile(self, xclbin_path, inst_path):
        self.compiles += 1
        image, stream = Path(xclbin_path), Path(inst_path)
        image.write_bytes(b"compiled image")
        stream.write_bytes(b"full-build instructions")
        (image.parent / f".{self.key}.xclbin.prj").mkdir()


class ProgramBuildTest(unittest.TestCase):
    @staticmethod
    def write_report(work, destination, *args):
        destination.write_text("verified fixture")

    def test_image_is_built_once_and_other_shapes_lower_only_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first, second = FakeDesign("first"), FakeDesign("second")
            with patch("program_build.write_code_resources", self.write_report):
                build_stream(first, out, "first", "shared.xclbin")
            def stream_only(design, destination, work):
                work.mkdir()
                destination.write_bytes(b"stream-only instructions")
            with patch("program_build._compile_stream", side_effect=stream_only) as lower:
                build_stream(second, out, "second", "shared.xclbin")
            self.assertEqual((first.compiles, second.compiles), (1, 0))
            lower.assert_called_once()
            self.assertEqual((out / "second.bin").read_bytes(), b"stream-only instructions")
            self.assertFalse((out / ".second.xclbin.prj").exists())

    def test_stream_lowering_inherits_the_image_compiler_flags(self):
        utils = types.ModuleType("aie.utils.compile.utils")
        utils.compile_mlir_module = Mock()
        modules = {name: types.ModuleType(name) for name in ("aie", "aie.utils", "aie.utils.compile")}
        modules["aie.utils.compile.utils"] = utils
        for flags in ((), ("--dynamic-objFifos",), ("--dynamic-objFifos", "--alloc-scheme=basic-sequential")):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
                compilable = types.SimpleNamespace(aiecc_flags=flags, generate_mlir=lambda: "module fixture")
                _compile_stream(types.SimpleNamespace(compilable=compilable), Path(tmp)/"out.bin", Path(tmp)/"work")
                options = utils.compile_mlir_module.call_args.kwargs["options"]
                self.assertEqual(options, ["--no-compile", "--no-link", *flags])

    def test_failed_resource_check_cannot_publish_a_loadable_program(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("program_build.write_code_resources", side_effect=ValueError("code overflow")):
                with self.assertRaisesRegex(ValueError, "code overflow"):
                    build_stream(FakeDesign("bad"), out, "bad", "shared.xclbin")
            self.assertFalse((out / "shared.xclbin").exists())
            self.assertFalse((out / "bad.bin").exists())

    def test_cached_image_without_a_resource_report_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "shared.xclbin").write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "missing resource report"):
                build_stream(FakeDesign("new"), out, "new", "shared.xclbin")


if __name__ == "__main__":
    unittest.main()
