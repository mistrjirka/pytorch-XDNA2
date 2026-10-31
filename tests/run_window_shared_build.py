"""Check shared-builder publication with the managed IRON Python, without hardware.

Run through xdna_tools/_run_iron.py. Compilation is mocked, but the real
builder emits and validates its MLIR before reaching the publication boundary.
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from window_shared import build_shared_window


class StreamPublicationTest(unittest.TestCase):
    def test_failed_lowering_preserves_the_previous_ready_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "program.xclbin").write_bytes(b"test image fixture")
            (out / "program.resources.json").write_text('{"test_fixture": true}')
            stream = out / "program.bin"
            stream.write_bytes(b"previous complete stream")

            def fail(module, *, insts_path, **kwargs):
                Path(insts_path).write_bytes(b"partial output")
                raise RuntimeError("lowering failed")

            with patch("window_shared.compile_mlir_module", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "lowering failed"):
                    build_shared_window(out, groups=1, wp=18, chunks=1)
            self.assertEqual(stream.read_bytes(), b"previous complete stream")

    def test_success_publishes_the_complete_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "program.xclbin").write_bytes(b"test image fixture")
            (out / "program.resources.json").write_text('{"test_fixture": true}')

            def lower(module, *, insts_path, **kwargs):
                self.assertFalse((out / "program.bin").exists())
                Path(insts_path).write_bytes(b"complete stream")

            with patch("window_shared.compile_mlir_module", side_effect=lower):
                build_shared_window(out, groups=1, wp=18, chunks=1)
            self.assertEqual((out / "program.bin").read_bytes(), b"complete stream")
            self.assertFalse((out / ".program.bin.tmp").exists())

    def test_rejected_resources_do_not_publish_the_image_or_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)

            def compile_image(module, *, insts_path, xclbin_path, **kwargs):
                Path(insts_path).write_bytes(b"complete stream")
                Path(xclbin_path).write_bytes(b"unverified test image fixture")

            with patch("window_shared.compile_external_kernel"), \
                    patch("window_shared.compile_mlir_module", side_effect=compile_image), \
                    patch("window_shared.write_code_resources", side_effect=ValueError("resource overflow")):
                with self.assertRaisesRegex(ValueError, "resource overflow"):
                    build_shared_window(out, groups=1, wp=18, chunks=1)
            self.assertFalse((out / "program.xclbin").exists())
            self.assertFalse((out / "program.bin").exists())


if __name__ == "__main__":
    unittest.main()
