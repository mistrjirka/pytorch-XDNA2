"""NPU generation detection and its gates.  No NPU, torch or package installation required."""
import io
import os
import shutil
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from xdna_tools import diagnostics, generation, toolchain


class GenerationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sysfs = Path(tmp.name)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        sysfs = patch.object(generation, "_SYSFS_ACCEL", str(self.sysfs))
        sysfs.start()
        self.addCleanup(sysfs.stop)

    def node(self, index, vendor, device):
        d = self.sysfs / f"accel{index}" / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text(f"0x{vendor}\n")
        (d / "device").write_text(f"0x{device}\n")

    def test_xdna1(self):
        self.node(0, "1022", "1502")
        self.assertEqual(generation.detect(), {"generation": "xdna1", "mlir_device": "npu1",
                                               "pci": "1022:1502", "forced": False})
        self.assertFalse(generation.npu_kernels_supported())
        self.assertEqual(generation.describe(), "XDNA1 (npu1, PCI 1022:1502)")
        self.assertEqual(generation.unsupported_message(),
                         "XDNA1 (npu1, PCI 1022:1502) is not supported yet: torch-xdna2 has NPU kernels for XDNA2 "
                         "(npu2) only and no CPU-only mode. See " + generation.SUPPORTED_HARDWARE_DOCS + ".")
        with self.assertRaises(generation.UnsupportedNPUError) as raised:
            generation.require_supported()
        self.assertIn("XDNA1 (npu1, PCI 1022:1502) is not supported yet", str(raised.exception))

    def test_xdna2(self):
        self.node(0, "1022", "17f0")
        self.assertEqual(generation.detect(), {"generation": "xdna2", "mlir_device": "npu2",
                                               "pci": "1022:17f0", "forced": False})
        self.assertTrue(generation.npu_kernels_supported())
        self.assertEqual(generation.require_supported()["generation"], "xdna2")

    def test_unknown_ids_are_conservative(self):
        for vendor, device in (("1022", "17f2"), ("1022", "1b0c"), ("8086", "17f0"), ("1022", "ffff")):
            with self.subTest(vendor=vendor, device=device):
                self.node(0, vendor, device)
                info = generation.detect()
                self.assertEqual((info["generation"], info["mlir_device"]), ("unknown", None))
                self.assertFalse(generation.npu_kernels_supported(info))
                with self.assertRaises(generation.UnsupportedNPUError):
                    generation.require_supported(info)
                shutil.rmtree(self.sysfs / "accel0")

    def test_no_device(self):
        self.assertEqual(generation.detect()["generation"], "none")
        self.assertFalse(generation.npu_kernels_supported())
        with self.assertRaises(generation.UnsupportedNPUError) as raised:
            generation.require_supported()
        self.assertIn("XDNA_FORCE_GENERATION=xdna2", str(raised.exception))

    def test_first_node_decides(self):
        self.node(0, "1022", "1502")
        self.node(1, "1022", "17f0")
        self.assertEqual(generation.detect()["generation"], "xdna1")

    def test_force_override(self):
        self.node(0, "1022", "17f0")
        os.environ["XDNA_FORCE_GENERATION"] = "XDNA1"
        info = generation.detect()
        self.assertEqual((info["generation"], info["mlir_device"], info["pci"], info["forced"]),
                         ("xdna1", "npu1", "1022:17f0", True))
        self.assertIn("testing only", generation.describe(info))
        os.environ["XDNA_FORCE_GENERATION"] = "xdna2"
        self.assertTrue(generation.npu_kernels_supported())

    def test_invalid_override_is_ignored_with_a_warning(self):
        self.node(0, "1022", "17f0")
        os.environ["XDNA_FORCE_GENERATION"] = "xdna3"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(generation.detect()["generation"], "xdna2")
        self.assertTrue(any("XDNA_FORCE_GENERATION" in str(w.message) for w in caught))

    def test_doctor_fails_on_unsupported_generation(self):
        for device in ("1502", "17f2"):
            self.node(0, "1022", device)
            entry = diagnostics._check_generation()
            self.assertEqual(entry["status"], "error")
            self.assertIn("is not supported yet", entry["detail"])
            self.assertEqual(diagnostics._blocking([entry]), [entry])
            self.assertEqual(diagnostics._check_iron()["status"], "ok")
            shutil.rmtree(self.sysfs / "accel0")
        self.node(0, "1022", "1502")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(diagnostics.main([]), 1)
        self.assertIn("[ERROR  ] npu-generation: XDNA1 (npu1, PCI 1022:1502) is not supported yet", out.getvalue())

    def test_doctor_xdna2_is_ok(self):
        self.node(0, "1022", "17f0")
        entry = diagnostics._check_generation()
        self.assertEqual(entry["status"], "ok")
        self.assertIn("XDNA2 (npu2, PCI 1022:17f0)", entry["detail"])

    def test_toolchain_never_builds_npu2_kernels_elsewhere(self):
        venv = Path("/nonexistent/venv")
        for device in ("1502", "17f2"):
            self.node(0, "1022", device)
            with self.assertRaises(toolchain.SetupError):
                toolchain.compiler_environment(venv)
            with patch.object(toolchain, "managed_python", return_value=None), \
                    patch.object(toolchain, "_supported_host"), self.assertRaises(toolchain.SetupError):
                toolchain.ensure_toolchain()
            shutil.rmtree(self.sysfs / "accel0")
        # XDNA2, or a build machine without an NPU, keeps the NPU2 environment.
        self.assertEqual(toolchain.compiler_environment(venv)["NPU2"], "1")
        self.node(0, "1022", "17f0")
        self.assertEqual(toolchain.compiler_environment(venv)["NPU2"], "1")


if __name__ == "__main__":
    unittest.main()
