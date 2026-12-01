"""Cold outcome publication and the bounded native decoder share one contract."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from program_catalogue import DwRequest, ProgramRequest
from program_outcome import export_program_outcome, program_requirement

SOURCE = "0123456789abcdef"
REQUEST = ProgramRequest((DwRequest(),))
CANONICAL = json.dumps(REQUEST.to_dict(), sort_keys=True, separators=(",", ":"))
CAPABILITIES = program_requirement(REQUEST.to_dict())["capabilities"]
CAPABILITY_BYTES = 4 + sum(4 + len(name.encode()) for name in CAPABILITIES)


def report():
    return {"schema": 2, "program": "shared_program", "source_identity": SOURCE, "stream_contract": REQUEST.stream_contract,
            "target": "npu2", "code_limit": 16384, "code_verified": True, "stack_verified": True,
            "data_placement_verified": True, "static_identity": "fedcba9876543210", "stack_budget": 128,
            "cores": [{"column": c, "row": r, "code_end": 32, "data": {"end": 512},
                       "stack": {"worst_case": 64, "reserved": 128}} for c in range(8) for r in range(2, 6)]}


def conflict():
    return {"schema": 1, "source_identity": SOURCE, "stream_contract": REQUEST.stream_contract,
            "request": [["dw", "dw"]], "proposal_identity": "fedcba9876543210", "message": "verified overflow",
            "conflict": {"resource": "core_data", "required": 65984, "capacity": 65536, "evidence": {"linked": "fixture"}}}


class ProgramOutcomeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise unittest.SkipTest("C++ compiler unavailable")
        cls.compiler = tempfile.TemporaryDirectory()
        folder = Path(cls.compiler.name)
        source, cls.binary = folder / "outcome.cpp", folder / "outcome"
        source.write_text(r'''
#include "program_outcome.h"
#include <cassert>
#include <iostream>
int main(int argc, char** argv) {
  assert(argc == 6);
  const std::string expected = argv[5];
  try {
    auto value = program_outcome::read(argv[1], argv[2], argv[3], argv[4]);
    if (expected == "bad") return 2;
    if (expected == "missing") { assert(!value); return 0; }
    assert(value);
    if (expected == "image") {
      const auto& image = std::get<program_outcome::Image>(value->result);
      assert(image.static_identity == "fedcba9876543210" && image.stack_budget == 128);
      assert(image.cores[0].code == 32 && image.cores[31].column == 7 && image.cores[31].row == 5);
    } else {
      const auto& failure = std::get<program_partition::Rejected>(value->result);
      assert(failure.resource == program_partition::Resource::CoreData && failure.required == 65984 && failure.capacity == 65536);
    }
  } catch (const std::exception& e) {
    if (expected == "bad") return 0;
    std::cerr << e.what() << '\n';
    return 3;
  }
}
''')
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                 str(source), "-o", str(cls.binary)], capture_output=True, text=True)
        if result.returncode:
            cls.compiler.cleanup()
            raise RuntimeError(result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.compiler.cleanup()

    def decode(self, path, expected, source=SOURCE, request=CANONICAL):
        result = subprocess.run([str(self.binary), str(path), source, REQUEST.identity, request, expected],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_outcomes_are_pending_until_publication_and_concurrent_exports_are_atomic(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / SOURCE / REQUEST.identity
            self.assertIsNone(export_program_outcome(folder, SOURCE, REQUEST.to_dict()))
            self.decode(directory / "program.outcome", "missing")
            directory.mkdir(parents=True)
            path = directory / "program.resources.json"
            path.write_text(json.dumps(report()))
            self.assertIsNone(export_program_outcome(folder, SOURCE, REQUEST.to_dict()))
            self.assertFalse((directory / "program.outcome").exists())
            (directory / "program.xclbin").write_bytes(b"fixture, not executed")
            with ThreadPoolExecutor(4) as workers:
                paths = list(workers.map(lambda _: export_program_outcome(folder, SOURCE, REQUEST.to_dict()), range(8)))
            self.assertEqual(set(paths), {directory / "program.outcome"})
            self.assertFalse(list(directory.glob(".program.outcome.*")))
            self.decode(paths[0], "image")
            self.decode(paths[0], "bad", source="fedcba9876543210")
            self.decode(paths[0], "bad", request=CANONICAL + " ")
            previous = paths[0].read_bytes()
            bad = report()
            bad["cores"][1] = bad["cores"][0]
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(RuntimeError, "unreadable program outcome"):
                export_program_outcome(folder, SOURCE, REQUEST.to_dict())
            self.assertEqual(paths[0].read_bytes(), previous)
            (directory / "program.xclbin").unlink()
            self.decode(paths[0], "bad")

    def test_native_decoder_rejects_truncation_trailing_bytes_and_forged_ready_facts(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / SOURCE / REQUEST.identity
            directory.mkdir(parents=True)
            (directory / "program.resources.json").write_text(json.dumps(report()))
            (directory / "program.xclbin").write_bytes(b"fixture, not executed")
            path = export_program_outcome(folder, SOURCE, REQUEST.to_dict())
            original = path.read_bytes()
            cases = [original[:n] for n in (0, 8, 12, 51, len(original) - 1)]
            cases += [original + b"extra", b"XDNAOUT3" + original[8:]]
            first_core = 52 + len(CANONICAL.encode()) + CAPABILITY_BYTES + 24
            capabilities = 52 + len(CANONICAL.encode())
            for offset, value in ((capabilities, 0), (capabilities, 0xffffffff), (capabilities + 4, 0)):
                changed = bytearray(original)
                struct.pack_into("<I", changed, offset, value)
                cases.append(bytes(changed))
            duplicate_caps = bytearray(original[:capabilities] + struct.pack("<I", 2) +
                                       original[capabilities + 4:capabilities + CAPABILITY_BYTES] * 2 +
                                       original[capabilities + CAPABILITY_BYTES:])
            struct.pack_into("<I", duplicate_caps, 8, len(duplicate_caps))
            cases.append(bytes(duplicate_caps))
            # Length, status, request length, stack budget, core count, duplicate
            # coordinates, code/data extent and reserved stack are independent.
            for offset, value in ((8, 0xffffffff), (12, 3), (48, 8193),
                                  (first_core - 8, 0), (first_core - 4, 31),
                                  (first_core + 24, 8), (first_core + 28, 6),
                                  (first_core + 8, 16385), (first_core + 12, 65537),
                                  (first_core + 16, 129), (first_core + 20, 64)):
                changed = bytearray(original)
                struct.pack_into("<I", changed, offset, value)
                cases.append(bytes(changed))
            # Duplicate the complete first coordinate, rather than changing just
            # one already-equal field.
            duplicate = bytearray(original)
            duplicate[first_core + 24:first_core + 32] = original[first_core:first_core + 8]
            cases.append(bytes(duplicate))
            invalid_static = bytearray(original)
            invalid_static[first_core - 24] = ord("G")
            cases.append(bytes(invalid_static))
            for value in cases:
                with self.subTest(size=len(value)):
                    path.write_bytes(value)
                    self.decode(path, "bad")

    def test_native_conflict_transport_cannot_invent_capacity_or_publish_with_an_image(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / SOURCE / REQUEST.identity
            directory.mkdir(parents=True)
            (directory / "program.conflict.json").write_text(json.dumps(conflict()))
            path = export_program_outcome(folder, SOURCE, REQUEST.to_dict())
            original = path.read_bytes()
            self.decode(path, "conflict")
            offset = 52 + len(CANONICAL.encode()) + CAPABILITY_BYTES
            for changed_offset, fmt, value in ((offset, "I", 3), (offset + 4, "Q", 65536),
                                                (offset + 4, "Q", 1 << 63), (offset + 12, "Q", 1024)):
                changed = bytearray(original)
                struct.pack_into("<" + fmt, changed, changed_offset, value)
                path.write_bytes(changed)
                self.decode(path, "bad")
            path.write_bytes(original)
            (directory / "program.xclbin").write_bytes(b"contradictory publication")
            self.decode(path, "bad")


if __name__ == "__main__":
    unittest.main()
