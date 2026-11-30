"""Exercise native instruction ownership and eviction without XRT or an NPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class InstructionCacheTest(unittest.TestCase):
    def test_in_flight_records_survive_eviction_and_completed_records_do_not_pin_flushes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "instruction_cache_test"
            subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(ROOT / "xdna_train/_native"),
                            "-I", str(ROOT / "xdna_train/_vendor/xrt_shim"),
                            str(ROOT / "tests/instruction_cache_test.cpp"), "-o", str(executable)],
                           check=True, capture_output=True, text=True, timeout=60)
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=10)
            self.assertIn("concurrent eviction OK", result.stdout)
            self.assertIn("bounded piece replay OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
